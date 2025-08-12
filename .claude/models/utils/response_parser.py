import json
import re
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass
from enum import Enum


class OutputFormat(Enum):
    TEXT = "text"
    JSON = "json"
    MARKDOWN = "markdown"
    CODE = "code"
    STRUCTURED = "structured"


@dataclass
class ParsedResponse:
    content: Any
    format: OutputFormat
    metadata: Optional[Dict] = None
    confidence: float = 1.0


class ResponseParser:
    
    def __init__(self):
        self.code_pattern = re.compile(r'```(\w+)?\n(.*?)\n```', re.DOTALL)
        self.json_pattern = re.compile(r'\{.*\}|\[.*\]', re.DOTALL)
        self.list_pattern = re.compile(r'^[\s]*[-*\d]+\.?\s+', re.MULTILINE)
        
    def parse(self, response: str, expected_format: Optional[OutputFormat] = None) -> ParsedResponse:
        if expected_format:
            return self._parse_specific_format(response, expected_format)
        return self._auto_detect_and_parse(response)
    
    def _auto_detect_and_parse(self, response: str) -> ParsedResponse:
        # Try JSON first
        json_result = self._try_parse_json(response)
        if json_result:
            return ParsedResponse(
                content=json_result,
                format=OutputFormat.JSON,
                confidence=0.95
            )
        
        # Check for code blocks
        code_blocks = self._extract_code_blocks(response)
        if code_blocks:
            return ParsedResponse(
                content=code_blocks,
                format=OutputFormat.CODE,
                metadata={"languages": [block.get("language") for block in code_blocks]},
                confidence=0.9
            )
        
        # Check for markdown structure
        if self._is_markdown(response):
            return ParsedResponse(
                content=self._parse_markdown(response),
                format=OutputFormat.MARKDOWN,
                confidence=0.85
            )
        
        # Default to text
        return ParsedResponse(
            content=response.strip(),
            format=OutputFormat.TEXT,
            confidence=1.0
        )
    
    def _parse_specific_format(self, response: str, format: OutputFormat) -> ParsedResponse:
        if format == OutputFormat.JSON:
            content = self._try_parse_json(response) or response
            return ParsedResponse(content=content, format=format)
        elif format == OutputFormat.CODE:
            content = self._extract_code_blocks(response) or [{"code": response}]
            return ParsedResponse(content=content, format=format)
        elif format == OutputFormat.MARKDOWN:
            content = self._parse_markdown(response)
            return ParsedResponse(content=content, format=format)
        elif format == OutputFormat.STRUCTURED:
            content = self._parse_structured(response)
            return ParsedResponse(content=content, format=format)
        else:
            return ParsedResponse(content=response, format=OutputFormat.TEXT)
    
    def _try_parse_json(self, text: str) -> Optional[Union[Dict, List]]:
        # First try direct parsing
        try:
            return json.loads(text)
        except:
            pass
        
        # Try to extract JSON from text
        matches = self.json_pattern.findall(text)
        for match in matches:
            try:
                return json.loads(match)
            except:
                continue
        return None
    
    def _extract_code_blocks(self, text: str) -> Optional[List[Dict]]:
        matches = self.code_pattern.findall(text)
        if not matches:
            return None
        
        blocks = []
        for language, code in matches:
            blocks.append({
                "language": language or "plain",
                "code": code.strip()
            })
        return blocks
    
    def _is_markdown(self, text: str) -> bool:
        markdown_indicators = [
            r'^#{1,6}\s',  # Headers
            r'\*\*.*\*\*',  # Bold
            r'\*.*\*',      # Italic
            r'\[.*\]\(.*\)', # Links
            r'^[-*]\s',     # Lists
            r'^\d+\.\s',    # Numbered lists
            r'^>\s',        # Blockquotes
            r'`.*`',        # Inline code
        ]
        
        for pattern in markdown_indicators:
            if re.search(pattern, text, re.MULTILINE):
                return True
        return False
    
    def _parse_markdown(self, text: str) -> Dict:
        result = {
            "raw": text,
            "headers": [],
            "lists": [],
            "code_blocks": [],
            "links": []
        }
        
        # Extract headers
        header_pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)
        for match in header_pattern.finditer(text):
            level = len(match.group(1))
            title = match.group(2)
            result["headers"].append({"level": level, "title": title})
        
        # Extract lists
        lines = text.split('\n')
        current_list = []
        for line in lines:
            if self.list_pattern.match(line):
                current_list.append(line.strip())
            elif current_list:
                result["lists"].append(current_list)
                current_list = []
        if current_list:
            result["lists"].append(current_list)
        
        # Extract code blocks
        result["code_blocks"] = self._extract_code_blocks(text) or []
        
        # Extract links
        link_pattern = re.compile(r'\[([^\]]+)\]\(([^\)]+)\)')
        for match in link_pattern.finditer(text):
            result["links"].append({
                "text": match.group(1),
                "url": match.group(2)
            })
        
        return result
    
    def _parse_structured(self, text: str) -> Dict:
        result = {
            "sections": [],
            "key_points": [],
            "action_items": []
        }
        
        # Split by double newlines for sections
        sections = text.split('\n\n')
        for section in sections:
            if section.strip():
                result["sections"].append(section.strip())
        
        # Extract key points (lines starting with specific markers)
        key_point_markers = ['important:', 'note:', 'key:', 'point:']
        for line in text.split('\n'):
            lower_line = line.lower().strip()
            for marker in key_point_markers:
                if lower_line.startswith(marker):
                    result["key_points"].append(line.strip())
                    break
        
        # Extract action items
        action_markers = ['todo:', 'action:', 'task:', 'step:']
        for line in text.split('\n'):
            lower_line = line.lower().strip()
            for marker in action_markers:
                if lower_line.startswith(marker):
                    result["action_items"].append(line.strip())
                    break
        
        return result
    
    def extract_function_calls(self, text: str) -> List[Dict]:
        function_pattern = re.compile(
            r'(?:function|tool):\s*(\w+)\s*\((.*?)\)',
            re.IGNORECASE | re.DOTALL
        )
        
        calls = []
        for match in function_pattern.finditer(text):
            function_name = match.group(1)
            args_str = match.group(2)
            
            # Try to parse arguments
            args = {}
            if args_str:
                # Simple key=value parsing
                arg_pattern = re.compile(r'(\w+)\s*=\s*([^,]+)')
                for arg_match in arg_pattern.finditer(args_str):
                    key = arg_match.group(1)
                    value = arg_match.group(2).strip().strip('"\'')
                    args[key] = value
            
            calls.append({
                "function": function_name,
                "arguments": args
            })
        
        return calls