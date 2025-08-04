# run_analysis.py

import argparse
import os
from viideo import VIIDEOAnalyzer

def main():
    """
    Main function to parse command-line arguments and run VIIDEO analysis
    on a specified video file.
    """
    # 1. Set up the argument parser
    parser = argparse.ArgumentParser(
        description="Analyze the perceptual quality of a video file using the VIIDEO algorithm. "
                    "A higher score indicates better quality."
    )
    
    # 2. Add the required video file argument
    parser.add_argument(
        '-v', '--video',
        dest='video_path',  # The name of the attribute in the parsed args
        required=True,      # This makes the argument mandatory
        help='Path to the video file to be analyzed (e.g., my_video.mp4)',
        type=str            # Ensure the input is treated as a string
    )

    # 3. Parse the arguments from the command line
    args = parser.parse_args()
    
    # 4. Validate the video file path
    video_path = args.video_path
    if not os.path.exists(video_path):
        print(f"Error: The specified video file does not exist: {video_path}")
        # The parser will exit if required args are missing, but we add our own check
        parser.exit(1)

    # 5. Run the analysis
    try:
        # Create an analyzer instance
        analyzer = VIIDEOAnalyzer()

        print(f"\n--- Analyzing Video: {os.path.basename(video_path)} ---")
        
        # Analyze the video and get the score
        score = analyzer.analyze(video_path)
        
        print("\n--- Analysis Complete ---")
        print(f">>> The VIIDEO quality score for '{os.path.basename(video_path)}' is: {score:.4f}")

    except Exception as e:
        print(f"\nAn error occurred during analysis: {e}")
        print("Please ensure the video file is valid and readable by OpenCV.")
        # print stack trace for debugging
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()