import AVFoundation
import AppKit
import CoreImage
import Foundation

// Usage:
//   video_helper info <video_path>
//   video_helper strip <video_path> <out_dir> <count> <max_dim>
//   video_helper frame <video_path> <time_sec> <out_png> <max_dim>
//   video_helper render <video_path> <cube_path> <out_mp4> [fog_amount] [grain_amount] [halation_amount]

let args = CommandLine.arguments
guard args.count >= 3 else {
    fputs("Usage: video_helper <info|strip|frame|render> <video_path> ...\n", stderr)
    exit(1)
}

let cmd = args[1]
let videoURL = URL(fileURLWithPath: args[2])
let asset = AVURLAsset(url: videoURL)
let duration = CMTimeGetSeconds(asset.duration)

let gen = AVAssetImageGenerator(asset: asset)
gen.appliesPreferredTrackTransform = true
gen.requestedTimeToleranceBefore = CMTime(seconds: 0.05, preferredTimescale: 600)
gen.requestedTimeToleranceAfter = CMTime(seconds: 0.05, preferredTimescale: 600)

func saveImage(_ cgImg: CGImage, to path: String, asJPEG: Bool) throws {
    let rep = NSBitmapImageRep(cgImage: cgImg)
    let data: Data?
    if asJPEG {
        data = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.82])
    } else {
        data = rep.representation(using: .png, properties: [:])
    }
    guard let outData = data else {
        throw NSError(domain: "video_helper", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to encode image"])
    }
    try outData.write(to: URL(fileURLWithPath: path))
}

func loadCubeLUT(path: String) throws -> (Int, Data) {
    let text = try String(contentsOfFile: path, encoding: .utf8)
    var size = 0
    var floats: [Float] = []
    for rawLine in text.split(separator: "\n", omittingEmptySubsequences: true) {
        let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        if line.isEmpty || line.hasPrefix("#") || line.hasPrefix("TITLE") || line.hasPrefix("DOMAIN_") {
            continue
        }
        if line.hasPrefix("LUT_3D_SIZE") {
            let parts = line.split(separator: " ")
            if parts.count >= 2, let n = Int(parts[1]) {
                size = n
                floats.reserveCapacity(n * n * n * 4)
            }
            continue
        }
        let parts = line.split(separator: " ")
        if parts.count >= 3, let r = Float(parts[0]), let g = Float(parts[1]), let b = Float(parts[2]) {
            floats.append(r)
            floats.append(g)
            floats.append(b)
            floats.append(1.0)
        }
    }
    guard size > 1, floats.count == size * size * size * 4 else {
        throw NSError(domain: "video_helper", code: 3, userInfo: [NSLocalizedDescriptionKey: "Invalid .cube LUT"])
    }
    let data = floats.withUnsafeBufferPointer { Data(buffer: $0) }
    return (size, data)
}

func renderVideo(cubePath: String, outPath: String, fogAmount: Float, grainAmount: Float, halationAmount: Float) throws {
    let (cubeSize, cubeData) = try loadCubeLUT(path: cubePath)
    guard let videoTrack = asset.tracks(withMediaType: .video).first else {
        throw NSError(domain: "video_helper", code: 4, userInfo: [NSLocalizedDescriptionKey: "No video track found"])
    }

    let outURL = URL(fileURLWithPath: outPath)
    try? FileManager.default.removeItem(at: outURL)

    let reader = try AVAssetReader(asset: asset)
    let readerVideoSettings: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
    ]
    let videoOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: readerVideoSettings)
    videoOutput.alwaysCopiesSampleData = false
    reader.add(videoOutput)

    var audioOutput: AVAssetReaderTrackOutput?
    if let audioTrack = asset.tracks(withMediaType: .audio).first {
        let ao = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM
        ])
        if reader.canAdd(ao) {
            reader.add(ao)
            audioOutput = ao
        }
    }

    let naturalSize = videoTrack.naturalSize
    let tx = videoTrack.preferredTransform
    let transformedRect = CGRect(origin: .zero, size: naturalSize).applying(tx)
    let width = max(2, Int(abs(transformedRect.width).rounded()))
    let height = max(2, Int(abs(transformedRect.height).rounded()))

    let writer = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
    let videoSettings: [String: Any] = [
        AVVideoCodecKey: AVVideoCodecType.h264,
        AVVideoWidthKey: width,
        AVVideoHeightKey: height,
        AVVideoCompressionPropertiesKey: [
            AVVideoAverageBitRateKey: max(8_000_000, width * height * 6)
        ]
    ]
    let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
    videoInput.expectsMediaDataInRealTime = false

    let adaptor = AVAssetWriterInputPixelBufferAdaptor(
        assetWriterInput: videoInput,
        sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
        ]
    )
    writer.add(videoInput)

    var audioInput: AVAssetWriterInput?
    if audioOutput != nil {
        let ai = AVAssetWriterInput(mediaType: .audio, outputSettings: [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: 44100,
            AVNumberOfChannelsKey: 2,
            AVEncoderBitRateKey: 192000,
        ])
        ai.expectsMediaDataInRealTime = false
        if writer.canAdd(ai) {
            writer.add(ai)
            audioInput = ai
        }
    }

    guard reader.startReading() else {
        throw reader.error ?? NSError(domain: "video_helper", code: 5, userInfo: [NSLocalizedDescriptionKey: "Reader failed"])
    }
    guard writer.startWriting() else {
        throw writer.error ?? NSError(domain: "video_helper", code: 6, userInfo: [NSLocalizedDescriptionKey: "Writer failed"])
    }
    writer.startSession(atSourceTime: .zero)

    // Disable CoreImage color management so CIColorCube receives exact raw [0,1] pixel values
    // matching the Python/NumPy preview pipeline 1:1.
    let ciContext = CIContext(options: [
        .useSoftwareRenderer: false,
        .workingColorSpace: NSNull(),
        .outputColorSpace: NSNull(),
    ])
    let lutFilter = CIFilter(name: "CIColorCube")!
    lutFilter.setValue(cubeSize, forKey: "inputCubeDimension")
    lutFilter.setValue(cubeData, forKey: "inputCubeData")

    let group = DispatchGroup()
    let vQueue = DispatchQueue(label: "opengrade.render.video")
    group.enter()
    videoInput.requestMediaDataWhenReady(on: vQueue) {
        while videoInput.isReadyForMoreMediaData {
            guard let sample = videoOutput.copyNextSampleBuffer() else {
                videoInput.markAsFinished()
                group.leave()
                return
            }
            guard let srcBuf = CMSampleBufferGetImageBuffer(sample) else { continue }
            let pts = CMSampleBufferGetPresentationTimeStamp(sample)

            var ciImg = CIImage(cvPixelBuffer: srcBuf, options: [.colorSpace: NSNull()])
            // Apply preferred track orientation so portrait/rotated iPhone clips stay upright
            let oriented = ciImg.transformed(by: tx)
            let extent = oriented.extent
            ciImg = oriented.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))

            lutFilter.setValue(ciImg, forKey: kCIInputImageKey)
            var graded = lutFilter.outputImage ?? ciImg

            if halationAmount > 0.01 {
                let hRadius = max(6.0, min(Double(width), Double(height)) * 0.018)
                let frameRect = CGRect(x: 0, y: 0, width: width, height: height)
                // Isolate bright highlights and bloom with warm red-orange film halation
                let hi = graded
                    .applyingFilter("CIColorMatrix", parameters: [
                        "inputRVector": CIVector(x: 2.5, y: 0, z: 0, w: 0),
                        "inputGVector": CIVector(x: 0, y: 2.5, z: 0, w: 0),
                        "inputBVector": CIVector(x: 0, y: 0, z: 2.5, w: 0),
                        "inputBiasVector": CIVector(x: -1.7, y: -1.7, z: -1.7, w: 0),
                    ])
                    .applyingFilter("CIColorClamp", parameters: [
                        "inputMinComponents": CIVector(x: 0, y: 0, z: 0, w: 0),
                        "inputMaxComponents": CIVector(x: 1, y: 1, z: 1, w: 1),
                    ])
                    .clampedToExtent()
                    .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: hRadius])
                    .cropped(to: frameRect)
                    .applyingFilter("CIColorMatrix", parameters: [
                        "inputRVector": CIVector(x: 0.65 * CGFloat(halationAmount), y: 0, z: 0, w: 0),
                        "inputGVector": CIVector(x: 0, y: 0.23 * CGFloat(halationAmount), z: 0, w: 0),
                        "inputBVector": CIVector(x: 0, y: 0, z: 0.05 * CGFloat(halationAmount), w: 0),
                    ])
                graded = hi.applyingFilter("CIScreenBlendMode", parameters: [kCIInputBackgroundImageKey: graded])
            }

            if fogAmount > 0.01 {
                let radius = max(12.0, min(Double(width), Double(height)) * 0.04)
                let mist = graded.clampedToExtent()
                    .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: radius])
                    .cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
                    .applyingFilter("CIColorMatrix", parameters: [
                        "inputRVector": CIVector(x: 0.22 * CGFloat(fogAmount), y: 0, z: 0, w: 0),
                        "inputGVector": CIVector(x: 0, y: 0.28 * CGFloat(fogAmount), z: 0, w: 0),
                        "inputBVector": CIVector(x: 0, y: 0, z: 0.30 * CGFloat(fogAmount), w: 0),
                        "inputBiasVector": CIVector(x: 0.01 * CGFloat(fogAmount), y: 0.03 * CGFloat(fogAmount), z: 0.035 * CGFloat(fogAmount), w: 0),
                    ])
                graded = mist.applyingFilter("CIScreenBlendMode", parameters: [kCIInputBackgroundImageKey: graded])
            }

            if grainAmount > 0.01 {
                let frameRect = CGRect(x: 0, y: 0, width: width, height: height)
                let shift = CGFloat((CMTimeGetSeconds(pts) * 997.0).truncatingRemainder(dividingBy: 500.0))
                if let noiseGen = CIFilter(name: "CIRandomGenerator"), let rawNoise = noiseGen.outputImage {
                    let amp = CGFloat(0.065 * grainAmount)
                    let monoGrain = rawNoise
                        .transformed(by: CGAffineTransform(translationX: shift, y: shift * 0.7))
                        .cropped(to: frameRect)
                        .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 0.55])
                        .cropped(to: frameRect)
                        .applyingFilter("CIColorMatrix", parameters: [
                            "inputRVector": CIVector(x: amp, y: 0, z: 0, w: 0),
                            "inputGVector": CIVector(x: amp, y: 0, z: 0, w: 0),
                            "inputBVector": CIVector(x: amp, y: 0, z: 0, w: 0),
                            "inputBiasVector": CIVector(x: -amp * 0.5, y: -amp * 0.5, z: -amp * 0.5, w: 0),
                        ])
                    graded = monoGrain.applyingFilter("CIAdditionCompositing", parameters: [kCIInputBackgroundImageKey: graded])
                        .applyingFilter("CIColorClamp", parameters: [
                            "inputMinComponents": CIVector(x: 0, y: 0, z: 0, w: 0),
                            "inputMaxComponents": CIVector(x: 1, y: 1, z: 1, w: 1),
                        ])
                }
            }

            if let pool = adaptor.pixelBufferPool {
                var dstBuf: CVPixelBuffer?
                if CVPixelBufferPoolCreatePixelBuffer(nil, pool, &dstBuf) == kCVReturnSuccess, let outBuf = dstBuf {
                    ciContext.render(graded, to: outBuf, bounds: CGRect(x: 0, y: 0, width: width, height: height), colorSpace: nil)
                    adaptor.append(outBuf, withPresentationTime: pts)
                }
            }
        }
    }

    if let ao = audioOutput, let ai = audioInput {
        let aQueue = DispatchQueue(label: "opengrade.render.audio")
        group.enter()
        ai.requestMediaDataWhenReady(on: aQueue) {
            while ai.isReadyForMoreMediaData {
                if let sample = ao.copyNextSampleBuffer() {
                    ai.append(sample)
                } else {
                    ai.markAsFinished()
                    group.leave()
                    return
                }
            }
        }
    }

    group.wait()
    let finishSem = DispatchSemaphore(value: 0)
    writer.finishWriting { finishSem.signal() }
    finishSem.wait()
    if writer.status == .failed {
        throw writer.error ?? NSError(domain: "video_helper", code: 7, userInfo: [NSLocalizedDescriptionKey: "Export failed"])
    }
    print("{\"status\":\"ok\",\"out\":\"\(outPath)\"}")
}

do {
    if cmd == "info" {
        print("{\"duration\": \(duration.isFinite ? duration : 0.0)}")
    } else if cmd == "frame" {
        guard args.count >= 6 else { exit(1) }
        let t = Double(args[3]) ?? 0.0
        let outPath = args[4]
        let maxDim = CGFloat(Double(args[5]) ?? 1920.0)
        gen.maximumSize = CGSize(width: maxDim, height: maxDim)
        let cmTime = CMTime(seconds: max(0.0, t), preferredTimescale: 600)
        let cgImg = try gen.copyCGImage(at: cmTime, actualTime: nil)
        try saveImage(cgImg, to: outPath, asJPEG: false)
    } else if cmd == "strip" {
        guard args.count >= 6 else { exit(1) }
        let outDir = args[3]
        let count = max(1, Int(args[4]) ?? 8)
        let maxDim = CGFloat(Double(args[5]) ?? 240.0)
        gen.maximumSize = CGSize(width: maxDim, height: maxDim)
        let dur = duration.isFinite ? max(0.0, duration) : 0.0
        for i in 0..<count {
            let t = dur > 0 ? (Double(i) / Double(max(1, count - 1))) * max(0.0, dur - 0.05) : 0.0
            let cmTime = CMTime(seconds: t, preferredTimescale: 600)
            let cgImg = try gen.copyCGImage(at: cmTime, actualTime: nil)
            try saveImage(cgImg, to: "\(outDir)/thumb_\(i).jpg", asJPEG: true)
        }
        print("{\"duration\": \(dur), \"count\": \(count)}")
    } else if cmd == "render" {
        guard args.count >= 5 else { exit(1) }
        let cubePath = args[3]
        let outPath = args[4]
        let fogAmount = args.count >= 6 ? (Float(args[5]) ?? 0.0) : 0.0
        let grainAmount = args.count >= 7 ? (Float(args[6]) ?? 0.0) : 0.0
        let halationAmount = args.count >= 8 ? (Float(args[7]) ?? 0.0) : 0.0
        try renderVideo(cubePath: cubePath, outPath: outPath, fogAmount: fogAmount, grainAmount: grainAmount, halationAmount: halationAmount)
    } else {
        exit(1)
    }
} catch {
    fputs("video_helper error: \(error.localizedDescription)\n", stderr)
    exit(1)
}
