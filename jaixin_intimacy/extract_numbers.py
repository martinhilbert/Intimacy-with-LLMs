import argparse

def extract_numbers(file_path):
    numbers = []
    with open(file_path, 'r') as file:
        for line in file:
            # Split by space, then get the last element
            parts = line.strip().split()
            if parts:
                last_part = parts[-1]  # The last part should be the number
                # Split by tab just in case, and attempt to convert to a float
                try:
                    number = float(last_part.split('\t')[-1])  # Capture number after tab if present
                    numbers.append(number)
                except ValueError:
                    print(f"Could not convert to float: {last_part}")  # Debugging output
            else:
                print(f"Line is empty or doesn't contain valid data: {line.strip()}")  # Debugging output
    return numbers

def save_numbers_to_file(numbers, output_file):
    if numbers:
        with open(output_file, 'w') as file:
            for number in numbers:
                file.write(f"{number}\n")
        print(f"Numbers have been saved to {output_file}")
    else:
        print("No numbers were found to write.")

# Set up argument parser
parser = argparse.ArgumentParser(description="Extract numbers from a file and save to a new file.")
parser.add_argument('input_file', help="Path to the input file.")
parser.add_argument('output_file', help="Path to the output file.")

# Parse command-line arguments
args = parser.parse_args()

# Extract numbers from the input file
numbers = extract_numbers(args.input_file)

# Save the extracted numbers to the output file
save_numbers_to_file(numbers, args.output_file)
