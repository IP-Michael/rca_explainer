"""
Ablation Test Suite for KG-RAG, RAG, and No-RAG
Loads questions from JSON, runs all three methods, and calculates accuracy
"""

import json
import re
import time
from typing import List, Dict, Any
from datetime import datetime
import os


class AblationTestSuite:
    """
    Run ablation tests comparing KG-RAG, RAG, and No-RAG
    """
    
    def __init__(self, kg_rag, vector_rag, no_rag, output_dir: str = "./ablation_results"):
        """
        Initialize test suite
        
        Args:
            kg_rag: KnowledgeGraphRAG instance
            vector_rag: VectorRAG instance
            no_rag: NoRAG instance
            output_dir: Directory to save results
        """
        self.kg_rag = kg_rag
        self.vector_rag = vector_rag
        self.no_rag = no_rag
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
    
    def load_questions_from_json(self, filepath: str) -> List[Dict[str, Any]]:
        """
        Load questions from JSON file. Supports two formats:
        1. Single JSON array: [["Q1", [...], "1"], ["Q2", [...], "2"], ...]
        2. JSON Lines (one array per line): ["Q1", [...], "1"]\n["Q2", [...], "2"]\n...
        
        Args:
            filepath: Path to JSON file
            
        Returns:
            List of question dictionaries with normalized structure
        """
        raw_questions = []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            
            # Try parsing as single JSON array first
            try:
                raw_questions = json.loads(content)
                print(f"📄 Loaded as single JSON array")
            except json.JSONDecodeError:
                # If that fails, try JSON Lines format (one array per line)
                print(f"📄 Attempting JSON Lines format...")
                for line_num, line in enumerate(content.split('\n'), 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        question_data = json.loads(line)
                        raw_questions.append(question_data)
                    except json.JSONDecodeError as e:
                        print(f"⚠️ Skipping malformed line {line_num}: {e}")
                        continue
        
        # Convert to normalized format
        questions = []
        for idx, item in enumerate(raw_questions):
            if len(item) != 3:
                print(f"⚠️ Skipping malformed question at index {idx}: {item}")
                continue
            
            question_text, options, correct_index = item
            
            # Convert correct_index from string to int (1-indexed to 0-indexed)
            try:
                correct_idx = int(correct_index) - 1  # Convert "3" -> 2 (0-indexed)
                if correct_idx < 0 or correct_idx >= len(options):
                    print(f"⚠️ Invalid correct_index {correct_index} for question {idx}")
                    continue
            except ValueError:
                print(f"⚠️ Invalid correct_index format '{correct_index}' for question {idx}")
                continue
            
            # Map to letter (A, B, C, D)
            correct_letter = chr(65 + correct_idx)  # 0->A, 1->B, 2->C, 3->D
            
            questions.append({
                'question': question_text,
                'options': options,
                'correct_answer': correct_letter,
                'original_index': idx
            })
        
        print(f"📚 Loaded {len(questions)} questions from {filepath}")
        return questions
    
    def parse_llm_response(self, response: str) -> str:
        """
        Parse LLM response to extract the answer option
        
        Args:
            response: Raw LLM response
            
        Returns:
            Extracted option (A, B, C, or D) or None if parsing fails
        """
        try:
            # Remove markdown code blocks if present
            response = re.sub(r'```json\s*', '', response)
            response = re.sub(r'```\s*', '', response)
            
            # Try to find JSON object
            json_match = re.search(r'\{[^}]*"answer"\s*:\s*"([A-D])"[^}]*\}', response, re.IGNORECASE | re.DOTALL)
            
            if json_match:
                option = json_match.group(1).upper()
                return option
            
            # Fallback: try to parse as JSON
            try:
                parsed = json.loads(response.strip())
                if 'answer' in parsed:
                    return str(parsed['answer']).upper().strip()
            except:
                pass
            
            # Last resort: look for single letter A-D
            single_letter = re.search(r'\b([A-D])\b', response)
            if single_letter:
                return single_letter.group(1)
            
            return None
            
        except Exception as e:
            print(f"   ⚠️ Error parsing response: {e}")
            return None
    
    def evaluate_answer(self, predicted: str, ground_truth: str, question: str) -> Dict[str, Any]:
        """
        Evaluate predicted answer against ground truth
        
        Args:
            predicted: Model's predicted answer (raw LLM output)
            ground_truth: Ground truth answer (option letter A/B/C/D)
            question: Original question
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Parse the predicted answer to get option
        predicted_option = self.parse_llm_response(predicted)
        
        # Ground truth is already a letter (A, B, C, or D)
        gt_option = str(ground_truth).upper().strip()
        
        # Calculate metrics
        exact_match = (predicted_option == gt_option) if predicted_option else False
        
        return {
            'predicted_option': predicted_option,
            'ground_truth_option': gt_option,
            'exact_match': exact_match,
            'parse_success': predicted_option is not None,
            'raw_predicted': predicted[:200] if predicted else None
        }
    
    def run_single_test(self, question_data: Dict[str, Any], method: str) -> Dict[str, Any]:
        """
        Run a single test for a specific method
        """
        question = question_data['question']
        ground_truth = question_data['correct_answer']
        options = question_data['options']
        
        start_time = time.time()
        
        try:
            if method == 'kg_rag':
                result = self.kg_rag.inference(question, options=options, top_k_chunks=3, depth=1)
                predicted = result['answer']
                context_length = len(result.get('combined_context', ''))
            
            elif method == 'rag':
                result = self.vector_rag.inference(question, options=options, top_k=3)
                predicted = result['answer']
                context_length = len(result.get('context', ''))
            
            elif method == 'no_rag':
                result = self.no_rag.inference(question, options=options)
                predicted = result['answer']
                context_length = 0
            
            else:
                raise ValueError(f"Unknown method: {method}")
            
            inference_time = time.time() - start_time
            
            # Evaluation
            metrics = self.evaluate_answer(predicted, ground_truth, question)
            
            return {
                'question': question,
                'options': options,
                'ground_truth': ground_truth,
                'predicted': predicted,
                'method': method,
                'inference_time': inference_time,
                'context_length': context_length,
                'metrics': metrics,
                'success': True,
                'error': None
            }
        
        except Exception as e:
            inference_time = time.time() - start_time
            return {
                'question': question,
                'ground_truth': ground_truth,
                'predicted': None,
                'method': method,
                'inference_time': inference_time,
                'context_length': 0,
                'metrics': None,
                'success': False,
                'error': str(e)
            }
    
    def run_ablation_study(self, questions: List[Dict[str, Any]], 
                          methods: List[str] = ['kg_rag', 'rag', 'no_rag']) -> Dict[str, Any]:
        """
        Run complete ablation study
        
        Args:
            questions: List of question dictionaries
            methods: List of methods to test
            
        Returns:
            Complete results dictionary
        """
        print("\n" + "="*80)
        print("STARTING ABLATION STUDY")
        print("="*80)
        print(f"Questions: {len(questions)}")
        print(f"Methods: {', '.join(methods)}")
        print("="*80 + "\n")
        
        all_results = {method: [] for method in methods}
        
        for idx, question_data in enumerate(questions[:500], 1):
            print(f"\n[{idx}/{len(questions)}] Processing question...")
            question = question_data['question']
            print(f"Q: {question[:100]}...")
            
            for method in methods:
                print(f"  → Running {method.upper()}...", end=' ')
                result = self.run_single_test(question_data, method)
                all_results[method].append(result)
                
                if result['success']:
                    print(f"✅ ({result['inference_time']:.2f}s)")
                else:
                    print(f"❌ Error: {result['error']}")
        
        # Calculate aggregate metrics
        summary = self.calculate_summary_metrics(all_results, methods)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(self.output_dir, f"ablation_results_{timestamp}.json")
        
        full_results = {
            'timestamp': timestamp,
            'num_questions': len(questions),
            'methods': methods,
            'summary': summary,
            'detailed_results': all_results
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(full_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Results saved to: {results_file}")
        
        return full_results
    
    def calculate_summary_metrics(self, all_results: Dict[str, List], 
                                  methods: List[str]) -> Dict[str, Any]:
        """
        Calculate summary metrics across all methods
        """
        summary = {}
        
        for method in methods:
            results = all_results[method]
            successful = [r for r in results if r['success']]
            
            if not successful:
                summary[method] = {
                    'total_questions': len(results),
                    'successful': 0,
                    'failed': len(results),
                    'error': 'All tests failed'
                }
                continue
            
            # Calculate MCQ accuracy
            parseable = [r for r in successful if r['metrics']['parse_success']]
            correct = [r for r in parseable if r['metrics']['exact_match']]
            
            # Aggregate metrics
            metrics = {
                'total_questions': len(results),
                'successful': len(successful),
                'failed': len(results) - len(successful),
                'parseable_responses': len(parseable),
                'parse_failure_rate': 1 - (len(parseable) / len(successful)) if successful else 1.0,
                'accuracy': len(correct) / len(parseable) if parseable else 0.0,
                'raw_accuracy': len(correct) / len(successful) if successful else 0.0,
                'avg_inference_time': sum(r['inference_time'] for r in successful) / len(successful),
                'avg_context_length': sum(r['context_length'] for r in successful) / len(successful),
            }
            
            summary[method] = metrics
        
        return summary
    
    def print_summary(self, summary: Dict[str, Any]):
        """
        Print formatted summary of results
        """
        print("\n" + "="*80)
        print("ABLATION STUDY RESULTS - MCQ ACCURACY")
        print("="*80)
        
        for method, metrics in summary.items():
            print(f"\n{method.upper().replace('_', '-')}")
            print("-" * 40)
            
            if 'error' in metrics:
                print(f"❌ {metrics['error']}")
                continue
            
            print(f"Questions: {metrics['successful']}/{metrics['total_questions']} successful")
            print(f"Parseable Responses: {metrics['parseable_responses']}/{metrics['successful']}")
            print(f"Parse Failure Rate: {metrics['parse_failure_rate']:.2%}")
            print(f"\n🎯 Accuracy Metrics:")
            print(f"  - MCQ Accuracy: {metrics['accuracy']:.2%} ({int(metrics['accuracy'] * metrics['parseable_responses'])}/{metrics['parseable_responses']} correct)")
            print(f"  - Raw Accuracy: {metrics['raw_accuracy']:.2%} (including parse failures)")
            print(f"\n⏱️ Performance:")
            print(f"  - Avg Inference Time: {metrics['avg_inference_time']:.2f}s")
            print(f"  - Avg Context Length: {metrics['avg_context_length']:.0f} chars")
        
        print("\n" + "="*80)
        
        # Comparison table
        print("\nCOMPARISON TABLE")
        print("-" * 80)
        print(f"{'Metric':<30} | {'KG-RAG':<12} | {'RAG':<12} | {'No-RAG':<12}")
        print("-" * 80)
        
        if all(method in summary for method in ['kg_rag', 'rag', 'no_rag']):
            metrics_to_compare = [
                ('MCQ Accuracy', 'accuracy', '.2%'),
                ('Parse Success Rate', lambda m: 1 - m['parse_failure_rate'], '.2%'),
                ('Inference Time (s)', 'avg_inference_time', '.2f'),
                ('Context Length (chars)', 'avg_context_length', '.0f'),
            ]
            
            for label, key, fmt in metrics_to_compare:
                if callable(key):
                    kg_val = key(summary['kg_rag'])
                    rag_val = key(summary['rag'])
                    no_rag_val = key(summary['no_rag'])
                else:
                    kg_val = summary['kg_rag'].get(key, 0)
                    rag_val = summary['rag'].get(key, 0)
                    no_rag_val = summary['no_rag'].get(key, 0)
                
                print(f"{label:<30} | {kg_val:{fmt}} | {rag_val:{fmt}} | {no_rag_val:{fmt}}")
        
        print("=" * 80)
        
        # Highlight best performing method
        if all(method in summary for method in ['kg_rag', 'rag', 'no_rag']):
            accuracies = {
                'KG-RAG': summary['kg_rag']['accuracy'],
                'RAG': summary['rag']['accuracy'],
                'No-RAG': summary['no_rag']['accuracy']
            }
            best_method = max(accuracies, key=accuracies.get)
            print(f"\n🏆 Best Performing Method: {best_method} ({accuracies[best_method]:.2%} accuracy)")
        
        print("=" * 80)


# --------------------------
# MAIN EXECUTION
# --------------------------
if __name__ == "__main__":
    # Import the inference classes
    from pipeline import KnowledgeGraphRAG, VectorRAG, NoRAG, OllamaLLM
    
    # Configuration
    NEO4J_URI = "bolt://localhost:7688"
    NEO4J_USERNAME = "neo4j"
    NEO4J_PASSWORD = "mypassword123"
    VECTOR_DB_PATH = "/home/michael/Desktop/imagegeneration/vector_db/oran_chunks.pkl"
    QUESTIONS_FILE = "/home/michael/Desktop/fin_H.json"  # Updated for JSON format
    OUTPUT_DIR = "./ablation_results"
    
    # Initialize LLM
    llm = OllamaLLM()
    
    # Initialize all three methods
    print("Initializing systems...")
    kg_rag = KnowledgeGraphRAG(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, 
                                VECTOR_DB_PATH, llm=llm)
    vector_rag = VectorRAG(VECTOR_DB_PATH, llm=llm)
    no_rag = NoRAG(llm=llm)
    
    # Initialize test suite
    test_suite = AblationTestSuite(kg_rag, vector_rag, no_rag, output_dir=OUTPUT_DIR)
    
    # Load questions (changed method name)
    questions = test_suite.load_questions_from_json(QUESTIONS_FILE)
    
    # Run ablation study
    results = test_suite.run_ablation_study(questions)
    
    # Print summary
    test_suite.print_summary(results['summary'])
    
    # Close connections
    kg_rag.close()
    
    print("\n✅ Ablation study complete!")