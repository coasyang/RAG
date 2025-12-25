"""
HanLP-based semantic text splitter component.
Uses HanLP for intelligent semantic text splitting with character limits.
"""

import re
from typing import List, Optional
from dataclasses import dataclass

try:
    import hanlp
    HANLP_AVAILABLE = True
except ImportError:
    HANLP_AVAILABLE = False

from ..models.document import Document
from ..utils.logger import LoggerMixin


@dataclass
class HanLPChunkConfig:
    """Configuration for HanLP text chunking."""
    min_chunk_size: int = 50  # 最小块大小（字符数）
    max_chunk_size: int = 4000  # 最大块大小（字符数）
    overlap_size: int = 100  # 重叠大小（字符数）


class HanLPTextSplitter(LoggerMixin):
    """
    Text splitter using HanLP for semantic segmentation.
    
    Features:
    - Semantic-aware splitting using HanLP
    - Character limit enforcement (50-4000)
    - Overlap support
    - Chinese text optimization
    """
    
    def __init__(self, config: Optional[HanLPChunkConfig] = None):
        """
        Initialize the HanLP text splitter.
        
        Args:
            config: Chunking configuration
        """
        if not HANLP_AVAILABLE:
            raise ImportError(
                "HanLP is required. Install with: pip install hanlp"
            )
        
        self.config = config or HanLPChunkConfig()
        
        # Validate configuration
        if self.config.min_chunk_size >= self.config.max_chunk_size:
            raise ValueError(
                f"min_chunk_size ({self.config.min_chunk_size}) must be less than "
                f"max_chunk_size ({self.config.max_chunk_size})"
            )
        
        if self.config.min_chunk_size < 1:
            raise ValueError(f"min_chunk_size must be at least 1, got {self.config.min_chunk_size}")
        
        # Initialize HanLP pipeline for sentence segmentation
        try:
            # 使用HanLP的句子分割功能
            # 注意：这里使用轻量级模型，如果需要更准确的分割可以使用更大的模型
            self.hanlp = hanlp.load(hanlp.pretrained.mtl.CLOSE_TOK_POS_NER_SRL_DEP_SDP_CON_ELECTRA_SMALL_ZH)
            self.log_info("HanLP model loaded successfully")
        except Exception as e:
            self.log_warning(f"Failed to load HanLP model: {str(e)}, using fallback method")
            self.hanlp = None
        
        self.log_info(
            f"HanLPTextSplitter initialized with min={self.config.min_chunk_size}, "
            f"max={self.config.max_chunk_size}, overlap={self.config.overlap_size}"
        )
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks using HanLP semantic segmentation.
        
        Args:
            text: Text to split
            
        Returns:
            List of text chunks (each between min_chunk_size and max_chunk_size characters)
        """
        if not text or not text.strip():
            return []
        
        self.log_debug(f"Splitting text of length {len(text)} using HanLP")
        
        # First, use HanLP to segment into sentences
        sentences = self._segment_sentences(text)
        
        # Then, combine sentences into chunks respecting size limits
        chunks = self._combine_sentences_into_chunks(sentences)
        
        # Validate and filter chunks
        valid_chunks = self._validate_chunks(chunks)
        
        self.log_info(f"Split text into {len(valid_chunks)} chunks using HanLP semantic segmentation")
        return valid_chunks
    
    def _segment_sentences(self, text: str) -> List[str]:
        """
        Segment text into sentences using HanLP.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        if self.hanlp is None:
            # Fallback: use simple regex-based sentence segmentation
            return self._fallback_sentence_segmentation(text)
        
        try:
            # Use HanLP to segment sentences
            # HanLP的tok/fine模型可以用于句子分割
            doc = self.hanlp(text)
            
            # Extract sentences from HanLP document
            sentences = []
            if hasattr(doc, 'sentences'):
                # If document has sentence segmentation
                for sent in doc.sentences:
                    if hasattr(sent, 'text'):
                        sentences.append(sent.text)
                    elif isinstance(sent, str):
                        sentences.append(sent)
                    else:
                        # Convert token list to text
                        sent_text = ''.join([str(tok) for tok in sent])
                        sentences.append(sent_text)
            else:
                # Fallback: use tokenization and reconstruct
                if hasattr(doc, 'tok'):
                    # Reconstruct text from tokens
                    for sent_tokens in doc['tok']:
                        sent_text = ''.join(sent_tokens)
                        sentences.append(sent_text)
                else:
                    # Last resort: use fallback
                    return self._fallback_sentence_segmentation(text)
            
            # Filter out empty sentences
            sentences = [s.strip() for s in sentences if s.strip()]
            
            return sentences if sentences else self._fallback_sentence_segmentation(text)
            
        except Exception as e:
            self.log_warning(f"HanLP sentence segmentation failed: {str(e)}, using fallback")
            return self._fallback_sentence_segmentation(text)
    
    def _fallback_sentence_segmentation(self, text: str) -> List[str]:
        """
        Fallback sentence segmentation using regex.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        # Chinese and English sentence delimiters
        sentence_pattern = r'[。！？；\n]+|[.!?;]+\s+'
        sentences = re.split(sentence_pattern, text)
        
        # Clean up sentences
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences if sentences else [text]
    
    def _combine_sentences_into_chunks(self, sentences: List[str]) -> List[str]:
        """
        Combine sentences into chunks respecting size limits.
        
        Args:
            sentences: List of sentences
            
        Returns:
            List of chunks
        """
        if not sentences:
            return []
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence_len = len(sentence)
            current_len = len(current_chunk)
            
            # Check if adding this sentence would exceed max size
            if current_len + sentence_len > self.config.max_chunk_size:
                # Current chunk is full, save it
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                
                # Start new chunk with current sentence
                # If sentence itself is too long, split it
                if sentence_len > self.config.max_chunk_size:
                    # Split long sentence into smaller pieces
                    sub_chunks = self._split_long_text(sentence)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = sentence
            else:
                # Add sentence to current chunk
                if current_chunk:
                    current_chunk += "\n" + sentence
                else:
                    current_chunk = sentence
            
            # If current chunk reaches a good size, consider saving it
            if len(current_chunk) >= self.config.max_chunk_size * 0.8:
                chunks.append(current_chunk.strip())
                current_chunk = ""
        
        # Add remaining chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _split_long_text(self, text: str) -> List[str]:
        """
        Split a long text that exceeds max_chunk_size.
        
        Args:
            text: Long text to split
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        
        while start < len(text):
            # Try to find a good break point
            end = min(start + self.config.max_chunk_size, len(text))
            
            # Look for sentence boundaries near the end
            if end < len(text):
                # Look back for a good break point
                lookback_start = max(start, end - 200)
                break_point = self._find_break_point(text, lookback_start, end)
                end = break_point
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = max(start + 1, end - self.config.overlap_size)
        
        return chunks
    
    def _find_break_point(self, text: str, start: int, preferred_end: int) -> int:
        """
        Find a good break point in text.
        
        Args:
            text: Full text
            start: Start position
            preferred_end: Preferred end position
            
        Returns:
            Better end position
        """
        # Look for sentence boundaries
        search_text = text[start:preferred_end]
        
        # Try different break patterns
        patterns = [
            r'[。！？；]\s*',  # Chinese sentence endings
            r'[.!?;]\s+',      # English sentence endings
            r'\n\s*',          # Line breaks
            r'[，,]\s*',        # Commas
            r'\s+',             # Whitespace
        ]
        
        for pattern in patterns:
            matches = list(re.finditer(pattern, search_text))
            if matches:
                # Use the last match before preferred end
                last_match = matches[-1]
                break_pos = start + last_match.end()
                if break_pos > start:
                    return break_pos
        
        # If no good break point found, use preferred end
        return preferred_end
    
    def _validate_chunks(self, chunks: List[str]) -> List[str]:
        """
        Validate chunks and ensure they meet size requirements.
        
        Args:
            chunks: List of chunks to validate
            
        Returns:
            List of valid chunks
        """
        valid_chunks = []
        
        for chunk in chunks:
            chunk_len = len(chunk)
            
            # Skip chunks that are too small
            if chunk_len < self.config.min_chunk_size:
                self.log_debug(f"Skipping chunk too small: {chunk_len} < {self.config.min_chunk_size}")
                # Try to merge with previous chunk if possible
                if valid_chunks and len(valid_chunks[-1]) + chunk_len <= self.config.max_chunk_size:
                    valid_chunks[-1] += "\n" + chunk
                continue
            
            # Split chunks that are too large
            if chunk_len > self.config.max_chunk_size:
                self.log_debug(f"Splitting chunk too large: {chunk_len} > {self.config.max_chunk_size}")
                sub_chunks = self._split_long_text(chunk)
                valid_chunks.extend(sub_chunks)
                continue
            
            # Valid chunk
            valid_chunks.append(chunk)
        
        # Final validation pass
        final_chunks = []
        for chunk in valid_chunks:
            chunk_len = len(chunk)
            if self.config.min_chunk_size <= chunk_len <= self.config.max_chunk_size:
                final_chunks.append(chunk)
            elif chunk_len < self.config.min_chunk_size:
                # Merge with previous if possible
                if final_chunks and len(final_chunks[-1]) + chunk_len <= self.config.max_chunk_size:
                    final_chunks[-1] += "\n" + chunk
            else:
                # Still too large, split again
                sub_chunks = self._split_long_text(chunk)
                final_chunks.extend([c for c in sub_chunks if self.config.min_chunk_size <= len(c) <= self.config.max_chunk_size])
        
        return final_chunks
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split multiple documents into chunks.
        
        Args:
            documents: List of documents to split
            
        Returns:
            List of document chunks (each between 50-4000 characters)
        """
        all_chunks = []
        
        self.log_info(f"Splitting {len(documents)} documents using HanLP semantic segmentation")
        
        for doc in documents:
            chunks = self.split_text(doc.content)
            
            for i, chunk_text in enumerate(chunks):
                # Validate chunk size
                chunk_len = len(chunk_text)
                if not (self.config.min_chunk_size <= chunk_len <= self.config.max_chunk_size):
                    self.log_warning(
                        f"Chunk {i} size {chunk_len} is outside range "
                        f"[{self.config.min_chunk_size}, {self.config.max_chunk_size}], skipping"
                    )
                    continue
                
                # Create new document for each chunk
                chunk_doc = Document(
                    content=chunk_text,
                    source=doc.source,
                    metadata={
                        **doc.metadata,
                        'parent_doc_id': doc.id,
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'chunk_size': chunk_len
                    }
                )
                all_chunks.append(chunk_doc)
        
        self.log_info(
            f"Created {len(all_chunks)} document chunks using HanLP "
            f"(size range: {self.config.min_chunk_size}-{self.config.max_chunk_size} chars)"
        )
        return all_chunks
    
    def get_chunk_stats(self, chunks: List[str]) -> dict:
        """
        Get statistics about the chunks.
        
        Args:
            chunks: List of chunks
            
        Returns:
            Dictionary with chunk statistics
        """
        if not chunks:
            return {
                'total_chunks': 0,
                'total_length': 0,
                'avg_chunk_size': 0,
                'min_chunk_size': 0,
                'max_chunk_size': 0,
                'valid_chunks': 0,
                'invalid_chunks': 0
            }
        
        chunk_sizes = [len(chunk) for chunk in chunks]
        valid_chunks = [
            c for c in chunks 
            if self.config.min_chunk_size <= len(c) <= self.config.max_chunk_size
        ]
        
        return {
            'total_chunks': len(chunks),
            'total_length': sum(chunk_sizes),
            'avg_chunk_size': sum(chunk_sizes) / len(chunk_sizes) if chunk_sizes else 0,
            'min_chunk_size': min(chunk_sizes) if chunk_sizes else 0,
            'max_chunk_size': max(chunk_sizes) if chunk_sizes else 0,
            'valid_chunks': len(valid_chunks),
            'invalid_chunks': len(chunks) - len(valid_chunks)
        }

