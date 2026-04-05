Gemma4 documentation: "https://huggingface.co/google/gemma-4-E2B"

This is a mission-critical "Day 0" implementation guide for a Senior ML Engineer. Since you are building a **completely new runtime** for the **Gemma 4 E2B** using `mlx-rs`, you aren't just wrapping a library—you are architecting the first native Rust implementation of Google’s PLE (Per-Layer Embedding) and Trimodal logic.

### 0. The Model Source
Set your `model_downloader` to fetch the following assets. Note that the "Effective" parameter count is deceptive; the total weight file is larger due to the PLE tables.

*   **Repository:** `mlx-community/gemma-4-e2b-4bit` (Hugging Face)
*   **Alternative (Unquantized):** `google/gemma-4-E2B` (For custom quantization)
*   **Key Files:** 
    *   `model.safetensors` (Ensure it contains `layers.{i}.ple.weight`)
    *   `preprocessor_config.json` (Vision/Audio patch settings)
    *   `tokenizer.json` (Gemma 4 specific tokens for `<|thought|>`)

---

### 1. Architectural Implementation TODOs
The engineer must implement the following custom `nn::Module` structures in Rust, as standard `mlx-rs` examples will not support these.

#### [ ] Task 1: The PLE-Injection Decoder Layer
Standard transformers look up embeddings once. Gemma 4 E2B looks them up **35 times** (once per layer).
*   **Implementation:** Modify the `DecoderLayer` struct. In the `forward` pass, take the `input_ids` (tokens) and perform a secondary lookup in `layers.{i}.ple.weight`.
*   **The Math:** `hidden_states = hidden_states + ple_embedding_layer.forward(input_ids)`.
*   **Optimization:** PLE tables are large. Ensure these are memory-mapped (`mmap`) to avoid bloating the heap.

#### [ ] Task 2: The "Zig-Zag" Hybrid Attention Block
*   **Logic:** Implement a conditional attention switcher. 
    *   **Even Layers:** Sliding Window Attention (SWA) with a 512-token window.
    *   **Odd Layers:** Global Attention using **p-RoPE** (Proportional Rotary Positional Embeddings).
    *   **Final Layer:** Hard-code to Global Attention regardless of index.
*   **Requirement:** Implement the `UnifiedKV` projection for Global layers to save VRAM on mobile.

#### [ ] Task 3: Trimodal Interleaver (The "Stitcher")
The model expects a single continuous stream of tensors. You must build the Rust logic to interleave them.
*   **Text:** Standard embedding lookup.
*   **Vision:** Implement a `ViT` encoder (~150M params). Convert images to patches, then project to model dimension. 
*   **Audio:** Implement a `FeatureExtractor` (likely Log-Mel Spectrograms) and the `AudioEncoder` (~300M params).
*   **The Merge:** Use `mlx::concat` to stitch: `[Text_Tokens, Vision_Tokens, Audio_Tokens]`.

---

### 2. Runtime & Optimization TODOs
Since this is a new runtime for iOS/macOS, it must be "Apple Silicon Native."

#### [ ] Task 4: Hardware-Aware KV Cache (PagedAttention)
*   **Goal:** Prevent memory spikes on 4GB-6GB iPhones.
*   **Action:** Implement a Paged KV Cache in Rust. Instead of pre-allocating a 128K context window, allocate "pages" of 16 tokens only as needed. Use `mlx_rs::ops::gather` to retrieve them during the attention pass.

#### [ ] Task 5: Thinking-State Streamer
*   **Logic:** Gemma 4 uses `<|channel|>thought` and `<|channel|>result`.
*   **Implementation:** Build a regex-based or token-based "Splitter" in the inference loop. Pipe the "thought" tokens to a background UI buffer and the "result" tokens to the primary UI.

#### [ ] Task 6: Quantization Kernel Overrides
*   **Task:** The `mlx-rs` default `quantize` might not support the new **Delta-GELU** activations used in Gemma 4.
*   **Action:** Verify if the weights use 4-bit (Q4_K_M) or 6-bit (Q6_K). If necessary, write a custom Metal kernel bridge in Rust to handle the dequantization of the PLE weights specifically.

---

### 3. iOS/Desktop Bridge TODOs
The "Runtime" must be accessible by your Swift/AppKit frontends.

#### [ ] Task 7: UniFFI or C-ABI Layer
*   Expose a `Gemma4Runtime` struct with these methods:
    *   `new(model_path: String) -> Self`
    *   `generate(input: TrimodalInput) -> Stream<String>`
    *   `set_thinking_mode(enabled: bool)`
*   Ensure all `MLX` arrays are cleared from the GPU command buffer after every generation to prevent "Background Task" kills on iOS.

#### [ ] Task 8: The Sharded Model Downloader
*   **Logic:** Implement a `ModelManager` that downloads `model.safetensors` in 256MB chunks.
*   **Safety:** Implement an integrity check using `SHA-256` after the final merge. If any PLE weight shard is corrupted, the model will output "NaN" or crash the Metal driver.

---

### Summary for the ML Engineer
> "You are building a **Native PLE-Aware Trimodal Engine**. Priority 1 is the PLE injection in the forward pass. Priority 2 is the Hybrid Attention switching. Do not use the standard `Llama` loader; you must write a custom `Gemma4Loader` that maps the `ple.weight` keys found in the Safetensors."

**Success Metric:** A first-token latency of **<200ms** on an iPhone 14 Pro using the **E2B** model.

--- More information ---

To build a completely new, trimodal runtime for **Gemma 4 E2B** in Rust that works across iOS and Desktop, you need a stack that balances low-level control (for the PLE architecture) with high-level performance (for Metal/Neural Engine acceleration).

Here are the specific crates you should use, categorized by their role in your architecture.

### 1\. The Core Engine & Runtimes

Since you are building a "completely new runtime," you have two paths. **Option A** is a high-level integration, while **Option B** is for the "boss battle" manual implementation.

  * **[`mistralrs`](https://crates.io/crates/mistralrs):** **(Highly Recommended)** As of April 2026, `mistral.rs` provides "Day-0" support for the entire Gemma 4 family. It handles the hybrid attention and trimodal inputs out-of-the-box while giving you a Rust SDK to embed into your app.
  * **[`mlx-rs`](https://www.google.com/search?q=https://github.com/awni/mlx-rs):** The foundational bindings for Apple’s MLX. Use this if you want to write the PLE (Per-Layer Embedding) injection logic yourself.
  * **[`trustformers-core`](https://www.google.com/search?q=https://crates.io/crates/trustformers-core):** A new, stable 2026 crate. It’s perfect for custom runtimes because it natively supports **PagedAttention** (essential for 4GB iPhones) and **FlashAttention-2**.

### 2\. Weight Loading & Memory Management

To handle the large PLE embedding tables without crashing older iOS devices, memory mapping is non-negotiable.

  * **[`safetensors`](https://www.google.com/search?q=https://crates.io/crates/safetensors):** The standard for loading Gemma 4 weights. It allows for zero-copy loading, which is critical for the \~1.8GB E2B model.
  * **[`memmap2`](https://www.google.com/search?q=https://crates.io/crates/memmap2):** Use this to map the `model.safetensors` file directly into memory. This lets the iOS kernel manage RAM pages, preventing "Out of Memory" (OOM) kills.
  * **[`half`](https://www.google.com/search?q=https://crates.io/crates/half):** Essential for handling `BF16` (Bfloat16) tensors, which is the native format for Gemma 4.

### 3\. Trimodal Pre-processing

Gemma 4 E2B doesn't just take strings; it needs image patches and audio spectrograms.

  * **[`tokenizers`](https://www.google.com/search?q=https://crates.io/crates/tokenizers):** Specifically for the `tokenizer.json`. It handles the new `<|thought|>` and trimodal tags.
  * **[`image`](https://www.google.com/search?q=https://crates.io/crates/image):** For resizing and normalizing images before they hit the Vision Encoder.
  * **[`hound`](https://www.google.com/search?q=https://crates.io/crates/hound) or [`cpal`](https://www.google.com/search?q=https://crates.io/crates/cpal):** Since E2B understands audio, you’ll use these to capture raw PCM from the microphone or read `.wav` files to feed the model's audio encoder.

### 4\. App & Platform Bridge

To get this Rust code running inside a Swift (iOS) or Desktop (Tauri/AppKit) app:

  * **[`uniffi`](https://www.google.com/search?q=https://crates.io/crates/uniffi):** The "magic glue." It generates the Swift bindings automatically so you can call `Gemma4.generate()` directly from your iOS frontend.
  * **[`tauri`](https://www.google.com/search?q=https://crates.io/crates/tauri):** If you want a unified Desktop app (macOS/Windows) using your Rust runtime as the backend.

-----

### Where to download the models

Set your `model_downloader` to point to these specific Hugging Face repositories:

| Model Variant | Use Case | Hugging Face Path |
| :--- | :--- | :--- |
| **Gemma 4 E2B (Instruction)** | **iOS Baseline** | `google/gemma-4-E2B-it` |
| **Gemma 4 E2B (4-bit MLX)** | **Fastest on Mobile** | `mlx-community/gemma-4-e2b-4bit` |
| **Gemma 4 E4B (Instruction)** | **High-end Desktop** | `google/gemma-4-E4B-it` |

### Implementation Pro-Tip for your ML Engineer:

When implementing the **PLE (Per-Layer Embedding)** logic in Rust:

1.  Load the base `embed_tokens.weight` as a global.
2.  Inside your `DecoderLayer` struct, add a `ple_embedding: Embedding` field.
3.  During the `forward` pass, ensure the engineer adds the output of the PLE lookup to the residual stream *before* the attention block.

$$x = x + \text{PLE}_{layer\_i}(\text{input\_ids})$$

This small addition is what gives the E2B its "Effective" 4B reasoning power while keeping the active parameter count low enough for your users on older hardware.
