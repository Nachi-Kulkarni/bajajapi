"""Tests for Multilingual Support"""

import unittest
from unittest.mock import patch, MagicMock, Mock
import sys
import os

# Add the parent directory to the path to import the modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_system.query_understanding.multilingual_support import (
    MultilingualSupport, 
    TranslationResult, 
    LanguageDetectionResult,
    Language
)

class TestMultilingualSupport(unittest.TestCase):
    """Test cases for MultilingualSupport"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.multilingual = MultilingualSupport()
    
    def test_language_detection_hindi(self):
        """Test detection of Hindi language"""
        hindi_texts = [
            "मेरी स्वास्थ्य बीमा पॉलिसी के बारे में जानकारी चाहिए",
            "जीवन बीमा की प्रीमियम कितनी है?",
            "मोटर बीमा क्लेम कैसे करें?",
            "यात्रा बीमा कवरेज क्या है?",
            "बीमा पॉलिसी के फायदे बताएं"
        ]
        
        for text in hindi_texts:
            with self.subTest(text=text):
                result = self.multilingual.detect_language(text)
                
                self.assertIsInstance(result, LanguageDetectionResult)
                self.assertEqual(result.detected_language, Language.HINDI)
                self.assertGreater(result.confidence, 0.7)
                self.assertTrue(result.is_supported)
    
    def test_language_detection_english(self):
        """Test detection of English language"""
        english_texts = [
            "What is the premium for health insurance?",
            "How to file a motor insurance claim?",
            "Life insurance policy benefits",
            "Travel insurance coverage details",
            "Insurance policy terms and conditions"
        ]
        
        for text in english_texts:
            with self.subTest(text=text):
                result = self.multilingual.detect_language(text)
                
                self.assertIsInstance(result, LanguageDetectionResult)
                self.assertEqual(result.detected_language, Language.ENGLISH)
                self.assertGreater(result.confidence, 0.8)
                self.assertTrue(result.is_supported)
    
    def test_language_detection_mixed(self):
        """Test detection of mixed language text"""
        mixed_texts = [
            "मेरी health insurance policy के बारे में बताएं",
            "Life insurance की premium कितनी है?",
            "Motor insurance claim कैसे file करें?",
            "Travel insurance coverage और benefits क्या हैं?"
        ]
        
        for text in mixed_texts:
            with self.subTest(text=text):
                result = self.multilingual.detect_language(text)
                
                self.assertIsInstance(result, LanguageDetectionResult)
                # Should detect the dominant language
                self.assertIn(result.detected_language, [Language.HINDI, Language.ENGLISH])
                self.assertGreater(result.confidence, 0.5)
                self.assertTrue(result.is_supported)
    
    def test_language_detection_unsupported(self):
        """Test detection of unsupported languages"""
        unsupported_texts = [
            "¿Cuál es la prima del seguro de salud?",  # Spanish
            "Qu'est-ce que la prime d'assurance santé?",  # French
            "Was ist die Krankenversicherungsprämie?",  # German
            "健康保険の保険料はいくらですか？",  # Japanese
            "什么是健康保险费？"  # Chinese
        ]
        
        for text in unsupported_texts:
            with self.subTest(text=text):
                result = self.multilingual.detect_language(text)
                
                self.assertIsInstance(result, LanguageDetectionResult)
                self.assertFalse(result.is_supported)
                # Should still detect a language, just not supported
                self.assertIsNotNone(result.detected_language)
    
    def test_hindi_to_english_translation(self):
        """Test Hindi to English translation"""
        translation_cases = [
            (
                "मेरी स्वास्थ्य बीमा पॉलिसी के बारे में जानकारी चाहिए",
                "health insurance policy information"
            ),
            (
                "जीवन बीमा की प्रीमियम कितनी है?",
                "life insurance premium"
            ),
            (
                "मोटर बीमा क्लेम कैसे करें?",
                "motor insurance claim"
            ),
            (
                "यात्रा बीमा कवरेज क्या है?",
                "travel insurance coverage"
            ),
            (
                "बीमा पॉलिसी के फायदे बताएं",
                "insurance policy benefits"
            )
        ]
        
        for hindi_text, expected_keywords in translation_cases:
            with self.subTest(text=hindi_text):
                result = self.multilingual.translate_hindi_to_english(hindi_text)
                
                self.assertIsInstance(result, TranslationResult)
                self.assertEqual(result.source_language, Language.HINDI)
                self.assertEqual(result.target_language, Language.ENGLISH)
                self.assertIsNotNone(result.translated_text)
                self.assertGreater(result.confidence, 0.6)
                
                # Check that key insurance terms are present in translation
                translated_lower = result.translated_text.lower()
                for keyword in expected_keywords.split():
                    if len(keyword) > 3:  # Skip short words
                        self.assertIn(keyword, translated_lower)
    
    def test_english_to_hindi_translation(self):
        """Test English to Hindi translation"""
        translation_cases = [
            (
                "What is health insurance premium?",
                ["स्वास्थ्य", "बीमा", "प्रीमियम"]
            ),
            (
                "How to file motor insurance claim?",
                ["मोटर", "बीमा", "क्लेम"]
            ),
            (
                "Life insurance policy benefits",
                ["जीवन", "बीमा", "पॉलिसी"]
            ),
            (
                "Travel insurance coverage details",
                ["यात्रा", "बीमा", "कवरेज"]
            )
        ]
        
        for english_text, expected_hindi_terms in translation_cases:
            with self.subTest(text=english_text):
                result = self.multilingual.translate_english_to_hindi(english_text)
                
                self.assertIsInstance(result, TranslationResult)
                self.assertEqual(result.source_language, Language.ENGLISH)
                self.assertEqual(result.target_language, Language.HINDI)
                self.assertIsNotNone(result.translated_text)
                self.assertGreater(result.confidence, 0.6)
                
                # Check that some Hindi insurance terms are present
                # Note: This is a basic check as exact translation may vary
                self.assertTrue(any(term in result.translated_text for term in expected_hindi_terms))
    
    def test_mixed_language_translation(self):
        """Test translation of mixed language text"""
        mixed_texts = [
            "मेरी health insurance policy के बारे में बताएं",
            "Life insurance की premium कितनी है?",
            "Motor insurance claim कैसे file करें?"
        ]
        
        for text in mixed_texts:
            with self.subTest(text=text):
                # First detect language
                detection = self.multilingual.detect_language(text)
                
                # Then translate based on dominant language
                if detection.detected_language == Language.HINDI:
                    result = self.multilingual.translate_hindi_to_english(text)
                    target_lang = Language.ENGLISH
                else:
                    result = self.multilingual.translate_english_to_hindi(text)
                    target_lang = Language.HINDI
                
                self.assertIsInstance(result, TranslationResult)
                self.assertEqual(result.target_language, target_lang)
                self.assertIsNotNone(result.translated_text)
    
    def test_insurance_term_translation(self):
        """Test translation of specific insurance terms"""
        insurance_terms = {
            # English to Hindi
            "premium": "प्रीमियम",
            "policy": "पॉलिसी",
            "claim": "क्लेम",
            "coverage": "कवरेज",
            "benefit": "लाभ",
            "deductible": "कटौती",
            "maturity": "परिपक्वता",
            "nominee": "नामांकित",
            "premium payment": "प्रीमियम भुगतान",
            "policy holder": "पॉलिसी धारक"
        }
        
        for english_term, expected_hindi in insurance_terms.items():
            with self.subTest(term=english_term):
                result = self.multilingual.translate_insurance_term(english_term, Language.HINDI)
                
                self.assertIsInstance(result, TranslationResult)
                self.assertEqual(result.source_language, Language.ENGLISH)
                self.assertEqual(result.target_language, Language.HINDI)
                
                # Check if expected Hindi term is in the translation
                # (allowing for variations in translation)
                self.assertTrue(
                    expected_hindi in result.translated_text or 
                    any(word in result.translated_text for word in expected_hindi.split())
                )
    
    def test_multilingual_embedding_support(self):
        """Test multilingual embedding generation"""
        test_texts = [
            ("health insurance premium", Language.ENGLISH),
            ("स्वास्थ्य बीमा प्रीमियम", Language.HINDI),
            ("मेरी health insurance policy", Language.HINDI)  # Mixed
        ]
        
        for text, expected_lang in test_texts:
            with self.subTest(text=text):
                embeddings = self.multilingual.get_multilingual_embeddings(text)
                
                self.assertIsInstance(embeddings, dict)
                self.assertIn('original', embeddings)
                self.assertIn('english', embeddings)
                
                # Check embedding dimensions
                self.assertEqual(len(embeddings['original']), 384)  # Sentence transformer dimension
                self.assertEqual(len(embeddings['english']), 384)
                
                # Embeddings should be different for different languages
                if expected_lang == Language.HINDI:
                    self.assertNotEqual(embeddings['original'], embeddings['english'])
    
    def test_query_preprocessing_multilingual(self):
        """Test multilingual query preprocessing"""
        test_cases = [
            (
                "मेरी स्वास्थ्य बीमा पॉलिसी के बारे में जानकारी चाहिए",
                Language.HINDI,
                "health insurance policy information"
            ),
            (
                "What is the premium for health insurance?",
                Language.ENGLISH,
                "premium health insurance"
            ),
            (
                "Life insurance की premium कितनी है?",
                Language.HINDI,  # Mixed but Hindi dominant
                "life insurance premium"
            )
        ]
        
        for query, expected_lang, expected_keywords in test_cases:
            with self.subTest(query=query):
                processed = self.multilingual.preprocess_multilingual_query(query)
                
                self.assertIsInstance(processed, dict)
                self.assertIn('original_query', processed)
                self.assertIn('detected_language', processed)
                self.assertIn('english_query', processed)
                self.assertIn('normalized_query', processed)
                
                self.assertEqual(processed['detected_language'], expected_lang)
                self.assertIsNotNone(processed['english_query'])
                
                # Check that key terms are preserved
                english_query_lower = processed['english_query'].lower()
                for keyword in expected_keywords.split():
                    if len(keyword) > 3:
                        self.assertIn(keyword, english_query_lower)
    
    def test_language_confidence_scoring(self):
        """Test language detection confidence scoring"""
        test_cases = [
            # High confidence cases
            ("What is health insurance premium?", 0.9),  # Pure English
            ("स्वास्थ्य बीमा प्रीमियम क्या है?", 0.9),  # Pure Hindi
            
            # Medium confidence cases
            ("Health insurance की premium", 0.6),  # Mixed
            ("मेरी policy के benefits", 0.6),  # Mixed
            
            # Lower confidence cases
            ("abc xyz 123", 0.3),  # Unclear text
            ("", 0.0)  # Empty text
        ]
        
        for text, min_expected_confidence in test_cases:
            with self.subTest(text=text):
                result = self.multilingual.detect_language(text)
                
                if text == "":
                    self.assertEqual(result.confidence, 0.0)
                else:
                    self.assertGreaterEqual(result.confidence, min_expected_confidence)
                    self.assertLessEqual(result.confidence, 1.0)
    
    def test_translation_quality_assessment(self):
        """Test translation quality assessment"""
        test_cases = [
            # High quality expected
            ("स्वास्थ्य बीमा", "health insurance", 0.8),
            ("जीवन बीमा", "life insurance", 0.8),
            
            # Medium quality expected
            ("बीमा पॉलिसी के फायदे", "insurance policy benefits", 0.6),
            
            # Lower quality expected (complex sentences)
            ("मेरी स्वास्थ्य बीमा पॉलिसी के तहत कौन से उपचार कवर होते हैं?", 
             "health insurance coverage treatment", 0.4)
        ]
        
        for hindi_text, expected_english_keywords, min_quality in test_cases:
            with self.subTest(text=hindi_text):
                result = self.multilingual.translate_hindi_to_english(hindi_text)
                
                # Assess translation quality
                quality_score = self.multilingual.assess_translation_quality(
                    hindi_text, result.translated_text
                )
                
                self.assertGreaterEqual(quality_score, min_quality)
                self.assertLessEqual(quality_score, 1.0)
    
    def test_batch_translation(self):
        """Test batch translation of multiple queries"""
        hindi_queries = [
            "स्वास्थ्य बीमा प्रीमियम क्या है?",
            "जीवन बीमा के फायदे बताएं",
            "मोटर बीमा क्लेम कैसे करें?",
            "यात्रा बीमा कवरेज क्या है?"
        ]
        
        results = self.multilingual.translate_batch_to_english(hindi_queries)
        
        self.assertEqual(len(results), len(hindi_queries))
        
        for i, result in enumerate(results):
            with self.subTest(query_index=i):
                self.assertIsInstance(result, TranslationResult)
                self.assertEqual(result.source_language, "hindi")
                self.assertEqual(result.target_language, "english")
                self.assertIsNotNone(result.translated_text)
                self.assertGreater(result.confidence, 0.5)
    
    def test_language_specific_preprocessing(self):
        """Test language-specific text preprocessing"""
        test_cases = [
            # Hindi preprocessing
            (
                "मेरी स्वास्थ्य बीमा पॉलिसी के बारे में जानकारी चाहिए।।।",
                Language.HINDI,
                "मेरी स्वास्थ्य बीमा पॉलिसी के बारे में जानकारी चाहिए"
            ),
            # English preprocessing
            (
                "What is the premium for health insurance???",
                Language.ENGLISH,
                "What is the premium for health insurance"
            )
        ]
        
        for text, language, expected_cleaned in test_cases:
            with self.subTest(text=text, language=language):
                cleaned = self.multilingual.preprocess_text(text, language)
                
                # Should remove excessive punctuation
                self.assertNotIn("???", cleaned)
                self.assertNotIn("।।।", cleaned)
                
                # Should preserve meaningful content
                if language == Language.HINDI:
                    self.assertIn("स्वास्थ्य", cleaned)
                    self.assertIn("बीमा", cleaned)
                else:
                    self.assertIn("premium", cleaned.lower())
                    self.assertIn("insurance", cleaned.lower())
    
    def test_cross_lingual_similarity(self):
        """Test cross-lingual semantic similarity"""
        similar_pairs = [
            ("health insurance", "स्वास्थ्य बीमा"),
            ("life insurance", "जीवन बीमा"),
            ("motor insurance", "मोटर बीमा"),
            ("travel insurance", "यात्रा बीमा")
        ]
        
        for english_text, hindi_text in similar_pairs:
            with self.subTest(english=english_text, hindi=hindi_text):
                similarity = self.multilingual.calculate_cross_lingual_similarity(
                    english_text, hindi_text
                )
                
                # Similar concepts should have high similarity
                self.assertGreater(similarity, 0.7)
                self.assertLessEqual(similarity, 1.0)
    
    def test_error_handling(self):
        """Test error handling for edge cases"""
        edge_cases = [
            None,
            "",
            "   ",
            "123456",
            "!@#$%^&*()",
            "a" * 1000  # Very long text
        ]
        
        for text in edge_cases:
            with self.subTest(text=text):
                # Language detection should handle gracefully
                detection_result = self.multilingual.detect_language(text)
                self.assertIsInstance(detection_result, LanguageDetectionResult)
                
                if text is None or text.strip() == "":
                    self.assertEqual(detection_result.confidence, 0.0)
                else:
                    self.assertGreaterEqual(detection_result.confidence, 0.0)
                    self.assertLessEqual(detection_result.confidence, 1.0)
    
    def test_translation_caching(self):
        """Test caching of translation results"""
        text = "स्वास्थ्य बीमा प्रीमियम"
        
        # First translation
        result1 = self.multilingual.translate_hindi_to_english(text)
        
        # Second translation (should use cache if implemented)
        result2 = self.multilingual.translate_hindi_to_english(text)
        
        # Results should be identical
        self.assertEqual(result1.translated_text, result2.translated_text)
        self.assertEqual(result1.confidence, result2.confidence)
    
    def test_translation_service_integration(self):
        """Test basic translation functionality"""
        result = self.multilingual.translate_hindi_to_english("स्वास्थ्य बीमा प्रीमियम")
        
        self.assertIsInstance(result, TranslationResult)
        self.assertIsInstance(result.translated_text, str)
        self.assertGreater(len(result.translated_text), 0)
        self.assertIsInstance(result.confidence, float)
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)
    
    def test_language_model_fallback(self):
        """Test fallback to rule-based translation when ML models fail"""
        # Test with a text that might cause ML model issues
        problematic_text = "बीमा" * 100  # Repetitive text
        
        result = self.multilingual.translate_to_english(problematic_text)
        
        # Should still return a result, even if using fallback
        self.assertIsInstance(result, TranslationResult)
        self.assertIsNotNone(result.translated_text)
        self.assertGreater(len(result.translated_text), 0)
    
    def test_custom_insurance_dictionary(self):
        """Test custom insurance term dictionary"""
        custom_terms = {
            "प्रीमियम": "premium",
            "पॉलिसी": "policy",
            "क्लेम": "claim",
            "कवरेज": "coverage",
            "नामांकित": "nominee",
            "परिपक्वता": "maturity"
        }
        
        for hindi_term, english_term in custom_terms.items():
            with self.subTest(hindi=hindi_term, english=english_term):
                result = self.multilingual.translate_insurance_term(
                    hindi_term, Language.ENGLISH
                )
                
                # Should use custom dictionary for insurance terms
                self.assertIn(english_term.lower(), result.translated_text.lower())
    
    def test_context_aware_translation(self):
        """Test context-aware translation for insurance domain"""
        context_cases = [
            # Same word, different contexts
            ("बीमा प्रीमियम", "insurance premium"),  # Insurance context
            ("फिल्म प्रीमियम", "film premium"),      # Entertainment context
        ]
        
        for hindi_text, expected_context in context_cases:
            with self.subTest(text=hindi_text):
                result = self.multilingual.translate_to_english(
                    hindi_text, 
                    context="insurance"
                )
                
                # Should consider insurance context in translation
                if "insurance" in expected_context:
                    self.assertIn("insurance", result.translated_text.lower())

class TestTranslationResult(unittest.TestCase):
    """Test cases for TranslationResult dataclass"""
    
    def test_translation_result_creation(self):
        """Test creation of TranslationResult object"""
        result = TranslationResult(
            original_text="स्वास्थ्य बीमा",
            translated_text="health insurance",
            source_language=Language.HINDI,
            target_language=Language.ENGLISH,
            confidence=0.95
        )
        
        self.assertEqual(result.original_text, "स्वास्थ्य बीमा")
        self.assertEqual(result.translated_text, "health insurance")
        self.assertEqual(result.source_language, Language.HINDI)
        self.assertEqual(result.target_language, Language.ENGLISH)
        self.assertEqual(result.confidence, 0.95)
    
    def test_translation_result_string_representation(self):
        """Test string representation of TranslationResult"""
        result = TranslationResult(
            original_text="test",
            translated_text="परीक्षण",
            source_language=Language.ENGLISH,
            target_language=Language.HINDI,
            confidence=0.8
        )
        
        str_repr = str(result)
        self.assertIn("test", str_repr)
        self.assertIn("परीक्षण", str_repr)
        self.assertIn("0.8", str_repr)

class TestLanguageDetectionResult(unittest.TestCase):
    """Test cases for LanguageDetectionResult dataclass"""
    
    def test_language_detection_result_creation(self):
        """Test creation of LanguageDetectionResult object"""
        result = LanguageDetectionResult(
            detected_language=Language.HINDI,
            confidence=0.9,
            is_supported=True
        )
        
        self.assertEqual(result.detected_language, Language.HINDI)
        self.assertEqual(result.confidence, 0.9)
        self.assertTrue(result.is_supported)
    
    def test_unsupported_language_detection(self):
        """Test detection result for unsupported language"""
        result = LanguageDetectionResult(
            detected_language="spanish",
            confidence=0.85,
            is_supported=False
        )
        
        self.assertEqual(result.detected_language, "spanish")
        self.assertEqual(result.confidence, 0.85)
        self.assertFalse(result.is_supported)

class TestLanguage(unittest.TestCase):
    """Test cases for Language enum"""
    
    def test_language_values(self):
        """Test Language enum values"""
        self.assertEqual(Language.ENGLISH.value, "en")
        self.assertEqual(Language.HINDI.value, "hi")
    
    def test_language_names(self):
        """Test Language enum names"""
        self.assertEqual(Language.ENGLISH.name, "ENGLISH")
        self.assertEqual(Language.HINDI.name, "HINDI")
    
    def test_language_from_code(self):
        """Test getting language from language code"""
        self.assertEqual(Language.from_code("en"), Language.ENGLISH)
        self.assertEqual(Language.from_code("hi"), Language.HINDI)
        
        # Test unsupported code
        with self.assertRaises(ValueError):
            Language.from_code("es")  # Spanish not supported

if __name__ == '__main__':
    unittest.main()