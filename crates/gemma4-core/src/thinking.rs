//! Thinking-state streaming parser
//!
//! Gemma 4 uses special tokens to separate "thinking" (internal reasoning)
//! from "result" (user-visible output). This module parses the token stream
//! and routes tokens to the appropriate channel.
//!
//! Channel markers:
//! - `<|channel|>thought` - Start of thinking/reasoning tokens
//! - `<|channel|>result` - Start of result/output tokens

/// Output channel for generated tokens
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// Internal reasoning (can be hidden from user)
    Thought,
    /// Final result (shown to user)
    Result,
}

impl Default for Channel {
    fn default() -> Self {
        Channel::Result
    }
}

/// A token annotated with its output channel
#[derive(Debug, Clone, PartialEq)]
pub struct ChanneledToken {
    /// The token text
    pub text: String,
    /// Which channel this token belongs to
    pub channel: Channel,
}

impl ChanneledToken {
    /// Create a new channeled token
    pub fn new(text: impl Into<String>, channel: Channel) -> Self {
        Self {
            text: text.into(),
            channel,
        }
    }

    /// Create a thought token
    pub fn thought(text: impl Into<String>) -> Self {
        Self::new(text, Channel::Thought)
    }

    /// Create a result token
    pub fn result(text: impl Into<String>) -> Self {
        Self::new(text, Channel::Result)
    }
}

/// State machine for parsing thinking-mode output
///
/// Buffers incoming tokens and emits them with channel annotations
/// when channel boundaries are detected.
#[derive(Debug)]
pub struct ThinkingParser {
    /// Current output channel
    current_channel: Channel,
    /// Buffer for partial token/tag matching
    buffer: String,
    /// Whether the parser has seen any channel tag yet
    initialized: bool,
}

impl Default for ThinkingParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkingParser {
    /// Channel marker for thought mode
    const THOUGHT_MARKER: &'static str = "<|channel|>thought";
    /// Channel marker for result mode
    const RESULT_MARKER: &'static str = "<|channel|>result";

    /// Create a new thinking parser
    ///
    /// Starts in Result channel by default (if no channel tag is seen,
    /// all output goes to Result).
    pub fn new() -> Self {
        Self {
            current_channel: Channel::Result,
            buffer: String::new(),
            initialized: false,
        }
    }

    /// Reset the parser state
    pub fn reset(&mut self) {
        self.current_channel = Channel::Result;
        self.buffer.clear();
        self.initialized = false;
    }

    /// Get the current channel
    pub fn current_channel(&self) -> Channel {
        self.current_channel
    }

    /// Feed a token to the parser
    ///
    /// Returns `Some(ChanneledToken)` when a complete token can be emitted,
    /// or `None` if more input is needed (e.g., buffering a potential tag).
    pub fn feed(&mut self, token: &str) -> Option<ChanneledToken> {
        self.buffer.push_str(token);
        self.try_emit()
    }

    /// Flush any remaining buffered content
    ///
    /// Call this at the end of generation to emit any buffered tokens.
    pub fn flush(&mut self) -> Option<ChanneledToken> {
        if self.buffer.is_empty() {
            return None;
        }

        let text = std::mem::take(&mut self.buffer);
        Some(ChanneledToken::new(text, self.current_channel))
    }

    /// Try to emit a token from the buffer
    fn try_emit(&mut self) -> Option<ChanneledToken> {
        // Check for thought channel marker
        if let Some(pos) = self.buffer.find(Self::THOUGHT_MARKER) {
            return self.handle_marker(pos, Self::THOUGHT_MARKER.len(), Channel::Thought);
        }

        // Check for result channel marker
        if let Some(pos) = self.buffer.find(Self::RESULT_MARKER) {
            return self.handle_marker(pos, Self::RESULT_MARKER.len(), Channel::Result);
        }

        // Check if we might be in the middle of a marker
        if self.could_be_partial_marker() {
            return None; // Keep buffering
        }

        // No marker found and not potentially partial - emit the buffer
        if !self.buffer.is_empty() {
            let text = std::mem::take(&mut self.buffer);
            return Some(ChanneledToken::new(text, self.current_channel));
        }

        None
    }

    /// Handle finding a channel marker in the buffer
    fn handle_marker(
        &mut self,
        marker_pos: usize,
        marker_len: usize,
        new_channel: Channel,
    ) -> Option<ChanneledToken> {
        // Text before the marker belongs to the old channel
        let pre_marker = self.buffer[..marker_pos].to_string();

        // Remove the marker and everything before it from the buffer
        self.buffer = self.buffer[marker_pos + marker_len..].to_string();

        // Switch to the new channel
        let old_channel = self.current_channel;
        self.current_channel = new_channel;
        self.initialized = true;

        // Emit text before the marker if any
        if !pre_marker.is_empty() {
            Some(ChanneledToken::new(pre_marker, old_channel))
        } else {
            // No text before marker, try to emit from remaining buffer
            self.try_emit()
        }
    }

    /// Check if the buffer could be the start of a channel marker
    fn could_be_partial_marker(&self) -> bool {
        if self.buffer.is_empty() {
            return false;
        }

        // Check if buffer could be start of thought marker
        if Self::THOUGHT_MARKER.starts_with(&self.buffer) {
            return true;
        }

        // Check if buffer could be start of result marker
        if Self::RESULT_MARKER.starts_with(&self.buffer) {
            return true;
        }

        // Check if buffer ends with something that could start a marker
        for i in 1..=self.buffer.len().min(Self::THOUGHT_MARKER.len()) {
            let suffix = &self.buffer[self.buffer.len() - i..];
            if Self::THOUGHT_MARKER.starts_with(suffix)
                || Self::RESULT_MARKER.starts_with(suffix)
            {
                return true;
            }
        }

        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_no_markers() {
        let mut parser = ThinkingParser::new();

        let result = parser.feed("Hello world");
        assert_eq!(
            result,
            Some(ChanneledToken::result("Hello world"))
        );
    }

    #[test]
    fn test_thought_then_result() {
        let mut parser = ThinkingParser::new();

        // Feed thought marker
        let result = parser.feed("<|channel|>thought");
        assert_eq!(result, None); // Marker consumed, no output yet

        // Feed thought content
        let result = parser.feed("I'm thinking...");
        assert_eq!(
            result,
            Some(ChanneledToken::thought("I'm thinking..."))
        );

        // Switch to result
        let result = parser.feed("<|channel|>result");
        assert_eq!(result, None);

        // Feed result content
        let result = parser.feed("Here's my answer");
        assert_eq!(
            result,
            Some(ChanneledToken::result("Here's my answer"))
        );
    }

    #[test]
    fn test_content_before_marker() {
        let mut parser = ThinkingParser::new();

        let result = parser.feed("Prefix<|channel|>thoughtThinking");
        // Should emit "Prefix" as result (default channel)
        assert_eq!(result, Some(ChanneledToken::result("Prefix")));

        // The "Thinking" part should still be in buffer
        let result = parser.feed(" more");
        assert_eq!(
            result,
            Some(ChanneledToken::thought("Thinking more"))
        );
    }

    #[test]
    fn test_partial_marker_buffering() {
        let mut parser = ThinkingParser::new();

        // Feed partial marker
        let result = parser.feed("<|channel|>");
        assert_eq!(result, None); // Should buffer

        // Complete the marker
        let result = parser.feed("thought");
        assert_eq!(result, None); // Marker consumed

        // Now feed content
        let result = parser.feed("thinking");
        assert_eq!(result, Some(ChanneledToken::thought("thinking")));
    }

    #[test]
    fn test_flush() {
        let mut parser = ThinkingParser::new();

        parser.feed("<|channel|>thought");
        parser.feed("partial");

        // Flush should emit buffered content
        // First, the "partial" should have been emitted already
        // Let's test with actual partial content
        let mut parser2 = ThinkingParser::new();
        parser2.feed("<|channel|>thought");
        parser2.feed("<"); // Partial marker, gets buffered

        let result = parser2.flush();
        assert_eq!(result, Some(ChanneledToken::thought("<")));
    }

    #[test]
    fn test_reset() {
        let mut parser = ThinkingParser::new();

        parser.feed("<|channel|>thought");
        parser.feed("thinking");
        assert_eq!(parser.current_channel(), Channel::Thought);

        parser.reset();
        assert_eq!(parser.current_channel(), Channel::Result);

        let result = parser.feed("fresh start");
        assert_eq!(result, Some(ChanneledToken::result("fresh start")));
    }
}
