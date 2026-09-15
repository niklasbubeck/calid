import csv
import numpy as np
import argparse
import sys


def calculate_mean_variance(csv_file):
    """
    Calculate mean and standard deviation for all metric columns in a CSV file,
    filtering out NaN and Inf values.
    
    Args:
        csv_file: Path to the CSV file containing metrics
        
    Returns:
        Dictionary with metric names as keys and (mean, std) tuples as values
    """
    metrics = {}
    
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        
        # Get all field names
        fieldnames = reader.fieldnames
        
        # Identify metric columns (numeric columns excluding metadata columns)
        metadata_columns = {'name', 'subject', 'num_iter', 'gen_order', 'mask_ratio'}
        metric_columns = [col for col in fieldnames if col not in metadata_columns]
        
        # Initialize lists for each metric
        for col in metric_columns:
            metrics[col] = []
        
        # Read all rows and collect metric values
        for row in reader:
            for col in metric_columns:
                value = row[col]
                # Skip empty values
                if value and value.strip():
                    try:
                        numeric_value = float(value)
                        if not np.isnan(numeric_value) and not np.isinf(numeric_value):
                            metrics[col].append(numeric_value)
                        # Skip nan or inf values
                    except ValueError:
                        # Skip non-numeric values
                        pass
    
    # Calculate mean and std for each metric
    results = {}
    for metric_name, values in metrics.items():
        if values:  # Only calculate if there are values
            mean = np.mean(values)
            std = np.std(values)
            results[metric_name] = (mean, std)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Calculate mean and standard deviation for metrics in a CSV file')
    parser.add_argument('csv_file', type=str, help='Path to the CSV file containing metrics')
    parser.add_argument('--output', '-o', type=str, help='Optional: Output file to save results (default: print to stdout)')
    
    args = parser.parse_args()
    
    # Calculate mean and variance
    results = calculate_mean_variance(args.csv_file)
    
    # Format output
    output_lines = []
    output_lines.append(f"Metrics from: {args.csv_file}")
    output_lines.append("=" * 60)
    output_lines.append(f"{'Metric':<20} {'Mean':<15} {'Std':<15}")
    output_lines.append("-" * 60)
    
    for metric_name, (mean, std) in sorted(results.items()):
        output_lines.append(f"{metric_name:<20} {mean:<15.6f} {std:<15.6f}")
    
    output_text = "\n".join(output_lines)
    
    # Write to file or stdout
    if args.output:
        with open(args.output, 'w') as f:
            f.write(output_text)
        print(f"Results saved to: {args.output}")
    else:
        print(output_text)


if __name__ == "__main__":
    main()
