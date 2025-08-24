import pandas as pd
import math

def collatz_memoized_dataset(limit=1000000):
    """
    Generates a rich dataset of Collatz sequences up to a specified limit using memoization for efficiency.

    Args:
        limit (int): The upper bound for the starting numbers (exclusive).

    Returns:
        pd.DataFrame: A DataFrame containing the calculated features for each number's sequence.
    """
    # Cache for storing pre-calculated sequence lengths to avoid redundant work
    memo = {1: 0}  # Base case: the sequence for 1 has 0 steps to reach 1
    
    # Store the full dataset with all calculated features
    data = []

    # Iterate through each number to generate its sequence and features
    for n_start in range(1, limit + 1):
        n = n_start
        path = [n]
        steps = 0
        peak = n
        even_count = 0
        odd_count = 0

        # This loop continues as long as we haven't reached a number already in our cache
        while n != 1 and n not in memo:
            # Check for potential overflow with large numbers. Python's integers handle this automatically,
            # but it's good practice to be mindful.
            
            # Apply the Collatz rules
            if n % 2 == 0:
                n = n // 2
                even_count += 1
            else:
                n = 3 * n + 1
                odd_count += 1
            
            path.append(n)
            steps += 1
            
            # Keep track of the highest value reached in the sequence
            if n > peak:
                peak = n
        
        # Now, we either reached 1 or found a number in our cache.
        # Calculate the total sequence length using the cached value.
        total_steps = steps + memo.get(n, 0)

        # Store the total length in our cache for future use
        memo[n_start] = total_steps
        
        # Append all the features to our dataset list
        data.append({
            'start_number': n_start,
            'sequence_length': total_steps,
            'peak_value': peak,
            'even_count': even_count,
            'odd_count': odd_count,
            'log_start_number': math.log(n_start) if n_start > 0 else 0, # Avoid log(0)
            'log_peak_value': math.log(peak) if peak > 0 else 0
        })

    # Convert the list of dictionaries into a pandas DataFrame for easy analysis
    df = pd.DataFrame(data)
    
    # Optional: save the DataFrame to a CSV file
    df.to_csv('collatz_dataset.csv', index=False)
    
    return df

# Run the function to generate the dataset
if __name__ == "__main__":
    print("Generating the Collatz dataset for the first 1,000,000 numbers...")
    dataset = collatz_memoized_dataset(limit=1000000)
    print("Dataset created successfully!")
    print(dataset.head()) # Display the first 5 rows of the dataset
