"""
Main execution script for Network Analysis Homework
Run all analyses or specific questions
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

def run_question_2():
    """Run Question 2: Basic Social Network Analysis"""
    print("\n" + "="*70)
    print("RUNNING QUESTION 2: Basic Social Network Analysis")
    print("="*70 + "\n")
    
    from src import q2_basic_analysis
    q2_basic_analysis.main()


def run_question_3():
    """Run Question 3: Assortativity Analysis"""
    print("\n" + "="*70)
    print("RUNNING QUESTION 3: Assortativity Analysis")
    print("="*70 + "\n")
    
    from src import q3_assortativity
    q3_assortativity.main()


def run_question_4():
    """Run Question 4: Link Prediction"""
    print("\n" + "="*70)
    print("RUNNING QUESTION 4: Link Prediction (Manual Implementation)")
    print("="*70 + "\n")
    
    from src import q4_link_prediction
    q4_link_prediction.main()


def run_question_5():
    """Run Question 5: Label Propagation"""
    print("\n" + "="*70)
    print("RUNNING QUESTION 5: Label Propagation")
    print("="*70 + "\n")
    
    from src import q5_label_propagation
    q5_label_propagation.main()


def run_question_6():
    """Run Question 6: Community Detection"""
    print("\n" + "="*70)
    print("RUNNING QUESTION 6: Community Detection")
    print("="*70 + "\n")
    
    from src import q6_community_detection
    q6_community_detection.main()


def main():
    parser = argparse.ArgumentParser(
        description='Network Analysis Homework - Main Execution Script'
    )
    parser.add_argument(
        '--question', 
        type=str, 
        choices=['2', '3', '4', '5', '6', 'all'],
        default='all',
        help='Which question to run (2-6, or "all" for all questions)'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("NETWORK ANALYSIS HOMEWORK - MAIN SCRIPT")
    print("="*70)
    
    if args.question == 'all':
        print("\nRunning all questions...\n")
        run_question_2()
        run_question_3()
        run_question_4()
        run_question_5()
        run_question_6()
    elif args.question == '2':
        run_question_2()
    elif args.question == '3':
        run_question_3()
    elif args.question == '4':
        run_question_4()
    elif args.question == '5':
        run_question_5()
    elif args.question == '6':
        run_question_6()
    
    print("\n" + "="*70)
    print("ALL ANALYSES COMPLETE!")
    print("="*70)
    print("\nResults saved in the results/ directory")
    print("Check subdirectories: q2/, q3/, q4/, q5/, q6/")


if __name__ == "__main__":
    main()
