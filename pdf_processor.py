import PyPDF2
import re
from typing import Dict, List
import os


class PDFProcessor:
    """Handles PDF text extraction and preprocessing"""
    
    @staticmethod
    def extract_text_from_pdf(pdf_path: str) -> str:
        """
        Extract text from PDF file
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Extracted text
        """
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                num_pages = len(pdf_reader.pages)
                
                print(f"📄 Processing PDF with {num_pages} pages...")
                
                for page_num in range(num_pages):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text()
            
            # Clean text
            text = PDFProcessor.clean_text(text)
            
            print(f"✓ Extracted {len(text)} characters from PDF")
            return text
        
        except Exception as e:
            print(f"❌ Error extracting text from PDF: {str(e)}")
            raise
    
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Clean extracted text
        
        Args:
            text: Raw text
        
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?;:()\-\']', '', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    @staticmethod
    def detect_structure(text: str) -> Dict:
        """
        Detect if the text contains multi-class or multi-label content
        
        Args:
            text: Input text
        
        Returns:
            Dictionary with structure information
        """
        # Split into potential sections
        sections = []
        
        # Look for section markers
        section_patterns = [
            r'\n\s*(?:Section|Article|Part)\s+\d+',
            r'\n\s*\d+\.\s+',
            r'\n\s*[A-Z][A-Z\s]+\n'
        ]
        
        for pattern in section_patterns:
            matches = re.finditer(pattern, text, re.MULTILINE)
            positions = [m.start() for m in matches]
            
            if len(positions) > 1:
                # Split text into sections
                for i in range(len(positions)):
                    start = positions[i]
                    end = positions[i + 1] if i + 1 < len(positions) else len(text)
                    section_text = text[start:end].strip()
                    
                    if len(section_text) > 50:  # Minimum section length
                        sections.append(section_text)
        
        # If no clear sections, treat as single document
        if not sections:
            sections = [text]
        
        # Analyze structure
        analysis = {
            'num_sections': len(sections),
            'is_multi_article': len(sections) > 1,
            'sections': sections,
            'total_length': len(text),
            'avg_section_length': sum(len(s) for s in sections) / len(sections) if sections else 0
        }
        
        # Determine classification type
        if len(sections) > 1 and analysis['avg_section_length'] > 100:
            analysis['suggested_type'] = 'multilabel'
            analysis['reason'] = 'Multiple distinct sections detected'
        else:
            analysis['suggested_type'] = 'multiclass'
            analysis['reason'] = 'Single coherent document'
        
        return analysis
    
    @staticmethod
    def split_into_articles(text: str, min_length: int = 100) -> List[str]:
        """
        Split text into individual articles if possible
        
        Args:
            text: Input text
            min_length: Minimum article length
        
        Returns:
            List of article texts
        """
        # Try to split by common separators
        separators = [
            '\n\n\n',  # Triple newline
            '\n---\n',  # Separator line
            '\n===\n',
            '\nArticle \d+',
        ]
        
        articles = [text]
        
        for separator in separators:
            if separator in text:
                potential_articles = re.split(separator, text)
                # Filter out short segments
                potential_articles = [
                    art.strip() for art in potential_articles 
                    if len(art.strip()) >= min_length
                ]
                
                if len(potential_articles) > 1:
                    articles = potential_articles
                    break
        
        return articles
    
    @staticmethod
    def extract_metadata(text: str) -> Dict:
        """
        Extract metadata from text (title, date, etc.)
        
        Args:
            text: Input text
        
        Returns:
            Dictionary with metadata
        """
        metadata = {
            'title': None,
            'date': None,
            'word_count': len(text.split()),
            'char_count': len(text)
        }
        
        # Extract potential title (first line or first substantial text)
        lines = text.split('\n')
        for line in lines[:5]:  # Check first 5 lines
            line = line.strip()
            if len(line) > 10 and len(line) < 200:
                metadata['title'] = line
                break
        
        # Extract date patterns
        date_patterns = [
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',  # MM/DD/YYYY
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b',  # Month DD, YYYY
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, text[:500], re.IGNORECASE)  # Check first 500 chars
            if match:
                metadata['date'] = match.group()
                break
        
        return metadata
    
    @staticmethod
    def validate_pdf(file_path: str, max_size_mb: int = 16) -> Dict:
        """
        Validate PDF file
        
        Args:
            file_path: Path to PDF file
            max_size_mb: Maximum file size in MB
        
        Returns:
            Validation result dictionary
        """
        result = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'file_size_mb': 0
        }
        
        # Check if file exists
        if not os.path.exists(file_path):
            result['valid'] = False
            result['errors'].append('File does not exist')
            return result
        
        # Check file size
        file_size = os.path.getsize(file_path) / (1024 * 1024)  # Convert to MB
        result['file_size_mb'] = round(file_size, 2)
        
        if file_size > max_size_mb:
            result['valid'] = False
            result['errors'].append(f'File size ({file_size:.2f} MB) exceeds maximum ({max_size_mb} MB)')
        
        # Check if it's a valid PDF
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                num_pages = len(pdf_reader.pages)
                
                if num_pages == 0:
                    result['valid'] = False
                    result['errors'].append('PDF has no pages')
                elif num_pages > 100:
                    result['warnings'].append(f'PDF has {num_pages} pages, processing may take time')
        
        except Exception as e:
            result['valid'] = False
            result['errors'].append(f'Invalid PDF file: {str(e)}')
        
        return result