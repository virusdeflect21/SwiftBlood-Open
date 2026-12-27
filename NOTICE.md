# SwiftBlood-Open distribution scope

The launcher script `swiftblood` and its accompanying original documentation are provided under [LICENSE-launcher](LICENSE-launcher) (MIT). That license does not apply to the SwiftBlood binary, private project source, or models.

The original project inference engine in this preview is distributed as a compiled binary for local model inference. It contains the project's native inference code and the Blood compiler/runtime library portions used by the build; it does not include the Blood compiler or source. The binary can be inspected or reverse engineered; withholding the implementation source is not a guarantee of secrecy.

Blood's MIT license, Unicode notice, and the full upstream third-party notices are retained verbatim in `third-party/`. The existing engine also contains compatibility implementation code based on the Apache-2.0 KLM project. Its license and derivative notice are retained there. These third-party licenses apply to the respective material. No KLM weights or lexical resources are bundled; the tested legacy KLM inference path requires separately supplied, permitted copies of the exact weight and lexical files.

No model weights, training data, private architecture implementation source, converters, or trainers are included. Only use models you are authorized to use.
