//! Quantization support for Gemma 4 models
//!
//! Supports loading Q4_K_M and Q6_K quantized weights from
//! mlx-community models.

use half::f16;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum QuantizationError {
    #[error("Invalid quantization format: {0}")]
    InvalidFormat(String),

    #[error("Block size mismatch: expected {expected}, got {actual}")]
    BlockSizeMismatch { expected: usize, actual: usize },

    #[error("Unsupported quantization type: {0}")]
    UnsupportedType(String),
}

/// Supported quantization types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)] // Preserve industry-standard names (Q4_K_M, Q6_K)
pub enum QuantizationType {
    /// No quantization (FP16/BF16)
    None,
    /// 4-bit quantization with K-quants (medium quality)
    Q4_K_M,
    /// 6-bit quantization with K-quants
    Q6_K,
    /// 8-bit quantization
    Q8_0,
}

impl QuantizationType {
    /// Parse quantization type from string
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_uppercase().as_str() {
            "NONE" | "FP16" | "BF16" | "F16" => Some(Self::None),
            "Q4_K_M" | "Q4_K" | "4BIT" => Some(Self::Q4_K_M),
            "Q6_K" | "6BIT" => Some(Self::Q6_K),
            "Q8_0" | "Q8" | "8BIT" => Some(Self::Q8_0),
            _ => None,
        }
    }

    /// Get bits per weight
    pub fn bits_per_weight(&self) -> f32 {
        match self {
            Self::None => 16.0,
            Self::Q4_K_M => 4.5, // Includes scale overhead
            Self::Q6_K => 6.5,
            Self::Q8_0 => 8.5,
        }
    }

    /// Get the block size for this quantization type
    pub fn block_size(&self) -> usize {
        match self {
            Self::None => 1,
            Self::Q4_K_M => 256,
            Self::Q6_K => 256,
            Self::Q8_0 => 32,
        }
    }
}

/// A quantized weight tensor
#[derive(Debug)]
pub struct QuantizedWeight {
    /// Quantization type
    pub quant_type: QuantizationType,
    /// Shape of the original tensor
    pub shape: Vec<usize>,
    /// Quantized data bytes
    pub data: Vec<u8>,
    /// Scale factors (per block)
    pub scales: Vec<f16>,
    /// Zero points (for asymmetric quantization)
    pub zeros: Option<Vec<f16>>,
}

impl QuantizedWeight {
    /// Create a new quantized weight
    pub fn new(
        quant_type: QuantizationType,
        shape: Vec<usize>,
        data: Vec<u8>,
        scales: Vec<f16>,
        zeros: Option<Vec<f16>>,
    ) -> Self {
        Self {
            quant_type,
            shape,
            data,
            scales,
            zeros,
        }
    }

    /// Get the number of elements in the original tensor
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Dequantize to f16 tensor
    ///
    /// This is used when the model backend doesn't support quantized ops.
    pub fn dequantize(&self) -> Result<Vec<f16>, QuantizationError> {
        match self.quant_type {
            QuantizationType::None => {
                // Just reinterpret bytes as f16
                let f16_data: Vec<f16> = self
                    .data
                    .chunks_exact(2)
                    .map(|chunk| f16::from_le_bytes([chunk[0], chunk[1]]))
                    .collect();
                Ok(f16_data)
            }
            QuantizationType::Q4_K_M => self.dequantize_q4_k_m(),
            QuantizationType::Q6_K => self.dequantize_q6_k(),
            QuantizationType::Q8_0 => self.dequantize_q8_0(),
        }
    }

    /// Dequantize Q4_K_M format
    fn dequantize_q4_k_m(&self) -> Result<Vec<f16>, QuantizationError> {
        let block_size = self.quant_type.block_size();
        let numel = self.numel();
        let num_blocks = (numel + block_size - 1) / block_size;

        if self.scales.len() < num_blocks {
            return Err(QuantizationError::BlockSizeMismatch {
                expected: num_blocks,
                actual: self.scales.len(),
            });
        }

        let mut output = Vec::with_capacity(numel);

        // Q4_K_M: Each byte contains 2 4-bit values
        // Scale is per block of 256 elements
        for (block_idx, scale) in self.scales.iter().enumerate().take(num_blocks) {
            let scale_f32 = scale.to_f32();
            let block_start = block_idx * block_size / 2; // 2 values per byte

            for byte_idx in 0..(block_size / 2) {
                if block_start + byte_idx >= self.data.len() {
                    break;
                }

                let byte = self.data[block_start + byte_idx];

                // Extract low and high nibbles
                let low = (byte & 0x0F) as i8 - 8; // Centered around 0
                let high = ((byte >> 4) & 0x0F) as i8 - 8;

                output.push(f16::from_f32(low as f32 * scale_f32));
                output.push(f16::from_f32(high as f32 * scale_f32));

                if output.len() >= numel {
                    break;
                }
            }
        }

        output.truncate(numel);
        Ok(output)
    }

    /// Dequantize Q6_K format
    fn dequantize_q6_k(&self) -> Result<Vec<f16>, QuantizationError> {
        let block_size = self.quant_type.block_size();
        let numel = self.numel();
        let num_blocks = (numel + block_size - 1) / block_size;

        if self.scales.len() < num_blocks {
            return Err(QuantizationError::BlockSizeMismatch {
                expected: num_blocks,
                actual: self.scales.len(),
            });
        }

        let mut output = Vec::with_capacity(numel);

        // Q6_K: 6 bits per value, packed
        // This is a simplified implementation
        for (block_idx, scale) in self.scales.iter().enumerate().take(num_blocks) {
            let scale_f32 = scale.to_f32();

            // Q6_K packing: 4 values in 3 bytes
            let bytes_per_block = (block_size * 6 + 7) / 8;
            let block_start = block_idx * bytes_per_block;

            let mut bit_offset = 0;
            for _ in 0..block_size {
                if output.len() >= numel {
                    break;
                }

                let byte_idx = block_start + bit_offset / 8;
                let bit_pos = bit_offset % 8;

                if byte_idx >= self.data.len() {
                    output.push(f16::ZERO);
                    continue;
                }

                // Extract 6-bit value (may span two bytes)
                let mut val = (self.data[byte_idx] >> bit_pos) as u8;
                if bit_pos > 2 && byte_idx + 1 < self.data.len() {
                    val |= (self.data[byte_idx + 1] << (8 - bit_pos)) as u8;
                }
                val &= 0x3F; // Keep only 6 bits

                let centered = (val as i8) - 32; // Center around 0
                output.push(f16::from_f32(centered as f32 * scale_f32));

                bit_offset += 6;
            }
        }

        output.truncate(numel);
        Ok(output)
    }

    /// Dequantize Q8_0 format
    fn dequantize_q8_0(&self) -> Result<Vec<f16>, QuantizationError> {
        let block_size = self.quant_type.block_size();
        let numel = self.numel();
        let num_blocks = (numel + block_size - 1) / block_size;

        if self.scales.len() < num_blocks {
            return Err(QuantizationError::BlockSizeMismatch {
                expected: num_blocks,
                actual: self.scales.len(),
            });
        }

        let mut output = Vec::with_capacity(numel);

        // Q8_0: Each byte is a signed 8-bit value
        for (block_idx, scale) in self.scales.iter().enumerate().take(num_blocks) {
            let scale_f32 = scale.to_f32();
            let block_start = block_idx * block_size;

            for i in 0..block_size {
                if block_start + i >= self.data.len() || output.len() >= numel {
                    break;
                }

                let val = self.data[block_start + i] as i8;
                output.push(f16::from_f32(val as f32 * scale_f32));
            }
        }

        output.truncate(numel);
        Ok(output)
    }
}

/// Detect quantization type from safetensors metadata
pub fn detect_quantization_type(metadata: &std::collections::HashMap<String, String>) -> QuantizationType {
    // Check for explicit quantization field
    if let Some(quant) = metadata.get("quantization") {
        if let Some(qt) = QuantizationType::from_str(quant) {
            return qt;
        }
    }

    // Check for mlx-community naming convention
    if let Some(format) = metadata.get("format") {
        if format.contains("4bit") || format.contains("q4") {
            return QuantizationType::Q4_K_M;
        }
        if format.contains("6bit") || format.contains("q6") {
            return QuantizationType::Q6_K;
        }
    }

    QuantizationType::None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantization_type_parsing() {
        assert_eq!(
            QuantizationType::from_str("Q4_K_M"),
            Some(QuantizationType::Q4_K_M)
        );
        assert_eq!(
            QuantizationType::from_str("4bit"),
            Some(QuantizationType::Q4_K_M)
        );
        assert_eq!(
            QuantizationType::from_str("fp16"),
            Some(QuantizationType::None)
        );
        assert_eq!(QuantizationType::from_str("unknown"), None);
    }

    #[test]
    fn test_bits_per_weight() {
        assert_eq!(QuantizationType::None.bits_per_weight(), 16.0);
        assert_eq!(QuantizationType::Q4_K_M.bits_per_weight(), 4.5);
    }

    #[test]
    fn test_block_size() {
        assert_eq!(QuantizationType::Q4_K_M.block_size(), 256);
        assert_eq!(QuantizationType::Q8_0.block_size(), 32);
    }
}
