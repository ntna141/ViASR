import ViASRInference
import ViASR2B

public enum Model: Sendable, Hashable {
    case viASR2B
}

public enum Inference: Sendable, Hashable {
    case automatic
    case ane
    case cpu
}

struct ModelRegistry {
    static func resolve(_ model: Model, _ inference: Inference) -> (inference: Inference, provider: any ModelProvider) {
        switch (model, inference) {
        case (.viASR2B, .automatic), (.viASR2B, .ane): (.ane, ViASR2B.Backend.ane)
        case (.viASR2B, .cpu): (.cpu, ViASR2B.Backend.cpu)
        }
    }
}
