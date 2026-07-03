#if canImport(CoreML)
import AudioCommon
import CoreML
import Foundation

extension WeSpeakerModel {

    /// Run CoreML inference to extract a 256-dim speaker embedding.
    ///
    /// Pads the mel spectrogram to the nearest enumerated shape (required by
    /// the CoreML model which uses EnumeratedShapes for the time dimension),
    /// runs prediction, and extracts the embedding.
    ///
    /// - Parameters:
    ///   - melSpec: flat Float array of log-mel features `[nFrames * 80]`
    ///   - nFrames: number of mel frames
    /// - Returns: 256-dim L2-normalized speaker embedding
    func embedCoreML(melSpec: [Float], nFrames: Int) throws -> [Float] {
        guard let model = coremlModel else {
            throw AudioModelError.inferenceFailed(
                operation: "SpeakerEmbedding", reason: "CoreML model not loaded")
        }

        // Find nearest enumerated length >= nFrames
        let targetLength = Self.enumeratedMelLengths.first { $0 >= nFrames }
            ?? Self.enumeratedMelLengths.last!

        // Create input: [1, targetLength, 80] float16
        // The CoreML model internally permutes (T,80) → (80,T) to match
        // the trained weight orientation (freq as height, time as width).
        let melArray = try MLMultiArray(
            shape: [1, targetLength as NSNumber, 80],
            dataType: .float16
        )
        // Fill with mel data (row-major: frame-major, 80 mels per frame);
        // remaining frames are zero-padded by fillFloat16.
        let copyCount = min(nFrames, targetLength) * 80
        melArray.fillFloat16(Array(melSpec.prefix(copyCount)))

        let input = try MLDictionaryFeatureProvider(dictionary: [
            "mel": MLFeatureValue(multiArray: melArray),
        ])

        let result = try model.prediction(from: input)

        // Extract "embedding" output: [1, 256]
        guard let embArray = result.featureValue(for: "embedding")?.multiArrayValue else {
            throw AudioModelError.inferenceFailed(
                operation: "SpeakerEmbedding", reason: "Missing 'embedding' output")
        }

        // Read 256 float16 values
        var embedding = embArray.float16Values(count: 256)

        // L2 normalize
        let norm = sqrt(embedding.reduce(Float(0)) { $0 + $1 * $1 })
        if norm > 1e-10 {
            for i in 0..<256 { embedding[i] /= norm }
        }

        return embedding
    }
}
#endif
