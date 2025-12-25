"""
Qwen language model component with HTTP API integration.
Handles answer generation using Qwen3-32B via HTTP interface.
"""

import json
import time
from typing import Optional, Dict, Any, Iterator
import requests

from ..models.config import SystemConfig
from ..utils.logger import LoggerMixin
from ..utils.exceptions import GenerationError, ModelConnectionError


class QwenLanguageModelHTTP(LoggerMixin):
    """
    Qwen language model for generating answers via HTTP API.
    
    Features:
    - Context-aware generation
    - Streaming support
    - Temperature and token control
    - Chinese language optimization
    - Qwen3-32B model support
    """
    
    def __init__(self, config: SystemConfig = None):
        """
        Initialize the Qwen language model.
        
        Args:
            config: System configuration containing API settings
        """
        from ..models.config import SystemConfig as Config
        
        self.config = config or Config()
        # TODO: 请修改为你自己的Qwen3-32B模型HTTP接口地址
        self.api_url = self.config.llm_api_url.rstrip('/')
        self.model_name = self.config.llm_model_name or "Qwen3-32B"  # 默认使用Qwen3-32B
        self.api_key = self.config.llm_api_key  # TODO: 请修改为你自己的API Key
        self.max_tokens = self.config.llm_max_tokens
        self.temperature = self.config.llm_temperature
        
        # API endpoints
        # 语言模型使用标准HTTP API接口（不使用Ollama）
        # 如果API地址已经包含/v1，则直接使用；否则添加/v1
        if "/v1" in self.api_url:
            base_url = self.api_url
        else:
            base_url = f"{self.api_url}/v1"
        
        self.chat_endpoint = f"{base_url}/chat/completions"  # OpenAI兼容格式
        self.completion_endpoint = f"{base_url}/completions"  # 备用端点
        
        # Session for connection pooling
        self.session = requests.Session()
        headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        }
        
        # Add API key to headers
        # TODO: 请根据你的实际API接口修改API Key的添加方式
        # 方式1: Bearer Token (常见)
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        # 方式2: X-API-Key (如果使用这种方式，取消下面的注释)
        # if self.api_key:
        #     headers['X-API-Key'] = self.api_key
        # 方式3: api-key (如果使用这种方式，取消下面的注释)
        # if self.api_key:
        #     headers['api-key'] = self.api_key
        
        self.session.headers.update(headers)
        
        self.log_info(f"QwenLanguageModelHTTP initialized with model: {self.model_name}")
        self.log_info(f"API URL: {self.api_url}")
        
        # Test connection on initialization
        self._test_connection()
    
    def _test_connection(self) -> None:
        """Test connection to language model API."""
        try:
            # TODO: 请根据你的实际API修改健康检查端点
            health_endpoint = f"{self.api_url}/health"  # 请修改为你自己的健康检查接口
            response = self.session.get(health_endpoint, timeout=10)
            if response.status_code == 200:
                self.log_info("Successfully connected to language model API")
            else:
                self.log_warning(f"Language model API returned status {response.status_code}")
        except Exception as e:
            self.log_warning(f"Failed to connect to language model API: {str(e)}")
            # Don't raise error, allow system to continue
    
    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        context: Optional[str] = None
    ) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate (uses config default if None)
            temperature: Temperature parameter (uses config default if None)
            context: Optional context to include in the prompt
            
        Returns:
            Generated text
            
        Raises:
            GenerationError: If generation fails
        """
        if not prompt or not prompt.strip():
            raise GenerationError("Empty prompt provided", model_name=self.model_name)
        
        try:
            max_tokens = max_tokens or self.max_tokens
            temperature = temperature if temperature is not None else self.temperature
            
            # Build full prompt with context if provided
            full_prompt = self._build_prompt(prompt, context)
            
            self.log_debug(f"Generating response for prompt: {full_prompt[:100]}...")
            
            start_time = time.time()
            
            # Call HTTP API
            response_text = self._call_chat_api(full_prompt, max_tokens, temperature)
            
            processing_time = time.time() - start_time
            self.log_info(f"Generated response in {processing_time:.3f}s, length: {len(response_text)}")
            
            return response_text
            
        except Exception as e:
            self.log_error(f"Text generation failed: {str(e)}", e)
            raise GenerationError(
                f"Text generation failed: {str(e)}",
                model_name=self.model_name
            )
    
    def generate_stream(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        context: Optional[str] = None
    ) -> Iterator[str]:
        """
        Generate text with streaming output.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Temperature parameter
            context: Optional context to include
            
        Yields:
            Text chunks as they are generated
        """
        if not prompt or not prompt.strip():
            raise GenerationError("Empty prompt provided", model_name=self.model_name)
        
        try:
            max_tokens = max_tokens or self.max_tokens
            temperature = temperature if temperature is not None else self.temperature
            
            full_prompt = self._build_prompt(prompt, context)
            
            # Call streaming API
            for chunk in self._call_stream_api(full_prompt, max_tokens, temperature):
                yield chunk
                
        except Exception as e:
            self.log_error(f"Streaming generation failed: {str(e)}", e)
            raise GenerationError(
                f"Streaming generation failed: {str(e)}",
                model_name=self.model_name
            )
    
    def _build_prompt(self, prompt: str, context: Optional[str] = None) -> str:
        """
        Build the full prompt with context.
        
        Args:
            prompt: Base prompt
            context: Optional context
            
        Returns:
            Full prompt string
        """
        if context:
            # RAG-style prompt with context
            full_prompt = f"""基于以下上下文信息回答问题。如果上下文中没有相关信息，请说明你不知道。

上下文：
{context}

问题：{prompt}

回答："""
        else:
            full_prompt = prompt
        
        return full_prompt
    
    def _call_chat_api(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float
    ) -> str:
        """
        Call chat completion API.
        
        Args:
            prompt: Full prompt
            max_tokens: Max tokens
            temperature: Temperature
            
        Returns:
            Generated text
        """
        # Ollama API格式
        is_ollama = "11434" in self.api_url or "ollama" in self.api_url.lower()
        
        if is_ollama:
            payload = {
                "model": self.model_name,
                "prompt": prompt,  # Ollama使用prompt字段
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature
                }
            }
        else:
            # 标准API格式
            payload = {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False
            }
        
        try:
            response = self.session.post(
                self.chat_endpoint,
                json=payload,
                timeout=120
            )
            
            if response.status_code != 200:
                raise GenerationError(
                    f"Language model API returned status {response.status_code}: {response.text}",
                    model_name=self.model_name
                )
            
            result = response.json()
            
            # TODO: 请根据你的实际API响应格式修改解析逻辑
            # 常见格式1: OpenAI兼容格式 {"choices": [{"message": {"content": "..."}}]}
            if 'choices' in result and len(result['choices']) > 0:
                return result['choices'][0].get('message', {}).get('content', '').strip()
            
            # 常见格式2: {"text": "..."}
            if 'text' in result:
                return result['text'].strip()
            
            # 常见格式3: {"response": "..."}
            if 'response' in result:
                return result['response'].strip()
            
            # 常见格式4: {"output": "..."}
            if 'output' in result:
                return result['output'].strip()
            
            raise GenerationError(
                f"Invalid response format from language model API: {result}",
                model_name=self.model_name
            )
                
        except requests.exceptions.RequestException as e:
            raise GenerationError(
                f"Network error calling language model API: {str(e)}",
                model_name=self.model_name
            )
        except json.JSONDecodeError as e:
            raise GenerationError(
                f"Invalid JSON response from language model API: {str(e)}",
                model_name=self.model_name
            )
    
    def _call_stream_api(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float
    ) -> Iterator[str]:
        """
        Call streaming API.
        
        Args:
            prompt: Full prompt
            max_tokens: Max tokens
            temperature: Temperature
            
        Yields:
            Text chunks
        """
        # TODO: 请根据你的实际API接口格式修改请求体
        # 标准HTTP API格式（OpenAI兼容）
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True
        }
        
        try:
            response = self.session.post(
                self.chat_endpoint,
                json=payload,
                stream=True,
                timeout=120
            )
            
            if response.status_code != 200:
                raise GenerationError(
                    f"Language model API returned status {response.status_code}: {response.text}",
                    model_name=self.model_name
                )
            
            for line in response.iter_lines():
                if line:
                    try:
                        # Handle SSE format: data: {...}
                        if line.startswith(b'data: '):
                            line = line[6:]
                        
                        chunk_data = json.loads(line)
                        
                        # TODO: 请根据你的实际API响应格式修改解析逻辑
                        # OpenAI格式: {"choices": [{"delta": {"content": "..."}}]}
                        if 'choices' in chunk_data and len(chunk_data['choices']) > 0:
                            content = chunk_data['choices'][0].get('delta', {}).get('content', '')
                            if content:
                                yield content
                        
                        # 其他格式: {"text": "..."}
                        if 'text' in chunk_data:
                            yield chunk_data['text']
                        
                        # 其他格式: {"response": "..."}
                        if 'response' in chunk_data:
                            yield chunk_data['response']
                        
                        if chunk_data.get('done', False):
                            break
                            
                    except json.JSONDecodeError:
                        continue
                        
        except requests.exceptions.RequestException as e:
            raise GenerationError(
                f"Network error calling language model streaming API: {str(e)}",
                model_name=self.model_name
            )
    
    def get_token_count(self, text: str) -> int:
        """
        Estimate token count for text.
        
        Args:
            text: Text to count
            
        Returns:
            Estimated token count
        """
        # Simple estimation: ~4 characters per token for Chinese/English mixed text
        return len(text) // 4
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the language model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "api_url": self.api_url,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature
        }
    
    def close(self) -> None:
        """Close the session and clean up resources."""
        if hasattr(self, 'session'):
            self.session.close()
            self.log_info("QwenLanguageModelHTTP session closed")

