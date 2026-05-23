import numpy as np
import re

def extract_evaluation_data(file_path):
    """
    Extract PSNR, LPIPS, and SSIM values from markdown evaluation file.
    
    Args:
        file_path (str): Path to the markdown file
        
    Returns:
        tuple: (psnr_values, lpips_values, ssim_values) as lists of floats
    """
    with open(file_path, 'r') as f:
        content = f.read()
    
    psnr_values = []
    lpips_values = []
    ssim_values = []
    
    # Split content into lines
    lines = content.strip().split('\n')
    
    # Find the data rows (skip headers and separators)
    data_started = False
    for line in lines:
        line = line.strip()
        
        # Skip empty lines and header/separator lines
        if not line or '|-----' in line or line.startswith('|  psnr') or line.startswith('|        results'):
            continue
            
        # Check if this is a data line with 3 numerical values
        if '|' in line:
            # Remove leading/trailing |, split by |, and clean whitespace
            parts = [part.strip() for part in line.split('|') if part.strip()]
            
            # Skip average row and FID row
            if len(parts) == 3 and not any(keyword in parts[0].lower() for keyword in ['avg', 'fid']):
                try:
                    # Try to convert all three parts to float
                    psnr = float(parts[0])
                    lpips = float(parts[1])
                    ssim = float(parts[2])
                    
                    psnr_values.append(psnr)
                    lpips_values.append(lpips)
                    ssim_values.append(ssim)
                except ValueError:
                    # Skip lines that can't be converted to numbers
                    continue
    
    return psnr_values, lpips_values, ssim_values

def calculate_statistics(values, metric_name):
    """Calculate and return statistics for a metric."""
    if not values:
        return None
        
    mean_val = np.mean(values)
    std_val = np.std(values, ddof=1)  # Sample standard deviation
    min_val = min(values)
    max_val = max(values)
    
    return {
        'name': metric_name,
        'mean': mean_val,
        'std': std_val,
        'min': min_val,
        'max': max_val,
        'count': len(values)
    }

def process_evaluation_file(file_path):
    """
    Process an evaluation markdown file and calculate statistics.
    
    Args:
        file_path (str): Path to the markdown file
    """
    print(f"Processing file: {file_path}")
    print("=" * 50)
    
    try:
        # Extract data
        psnr_values, lpips_values, ssim_values = extract_evaluation_data(file_path)
        
        if not psnr_values:
            print("No data found in the file. Please check the file format.")
            return
        
        # Calculate statistics for each metric
        psnr_stats = calculate_statistics(psnr_values, 'PSNR')
        lpips_stats = calculate_statistics(lpips_values, 'LPIPS')
        ssim_stats = calculate_statistics(ssim_values, 'SSIM')
        
        # Display results
        for stats in [psnr_stats, lpips_stats, ssim_stats]:
            print(f"{stats['name']}:")
            print(f"  Mean: {stats['mean']:.3f}")
            print(f"  Std:  {stats['std']:.3f}")
            print(f"  Range: [{stats['min']:.3f}, {stats['max']:.3f}]")
            print()
        
        print(f"Sample size: {psnr_stats['count']}")
        print("=" * 50)
        
        return {
            'psnr': psnr_stats,
            'lpips': lpips_stats,
            'ssim': ssim_stats
        }
        
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
    except Exception as e:
        print(f"Error processing file: {e}")

# Example usage:
if __name__ == "__main__":
    # Process the current eval.md file
    file_path = "exps/temp/eval.md"
    results = process_evaluation_file(file_path)
    
    # You can easily process multiple files:
    # for file_name in ["eval.md", "eval2.md", "eval3.md"]:
    #     results = process_evaluation_file(file_name)
    #     print()  # Add spacing between files