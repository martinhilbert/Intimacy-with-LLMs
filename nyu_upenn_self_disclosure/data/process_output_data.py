# Read the file and process the values
with open("min_model_output.txt", "r") as f:
    data = f.read().strip()  # Read the entire file and remove extra spaces/newlines

# Remove brackets and split values by commas
cleaned_data = data.replace("[", "").replace("]", "").split(",")

# Convert non-empty values to float and print each on a new line
with open("processed_output_2.txt", "w") as f:
    for val in cleaned_data:
        val = val.strip()  # Remove leading/trailing spaces
        if val:  # Ensure it's not empty
            print(float(val))  # Print each number on a new line
            f.write(f"{float(val)}\n")  # Write to file with newline
