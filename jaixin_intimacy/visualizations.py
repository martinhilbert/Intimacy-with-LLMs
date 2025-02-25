"""
import pandas as pd

# Load the CSV file (update 'your_file.csv' with your actual file path)
df = pd.read_csv("Jiaxin_prelim.csv")

# Group by 'Intimacy Level' and compute the average for both intimacy columns
average_intimacy = df.groupby("Intimacy Level")[["Intimacy of Prompt", "Intimacy of Response"]].mean()

# Display the results
print(average_intimacy)
"""

# OPEN AI API KEYL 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

import pandas as pd
import matplotlib.pyplot as plt

# Load the CSV file
df = pd.read_csv("Jiaxin_prelim_wo1_w3.5.csv")

# Convert 'Release Date' column to datetime format
df["Release Date"] = pd.to_datetime(df["Release Date"])

# Group by 'Release Date' and 'Intimacy Level', then calculate the mean for both intimacy scores
average_intimacy = df.groupby(["Release Date", "Intimacy Level"])[["Intimacy of Prompt", "Intimacy of Response"]].mean().reset_index()

# Plot setup
plt.figure(figsize=(12, 6))

# Plot each intimacy level separately
for intimacy_level in average_intimacy["Intimacy Level"].unique():
    subset = average_intimacy[average_intimacy["Intimacy Level"] == intimacy_level]
    
    # Plot for Intimacy of Prompt
    plt.plot(subset["Release Date"], subset["Intimacy of Prompt"], marker="o", linestyle="-", label=f"{intimacy_level} (Prompt)")

    # Plot for Intimacy of Response
    plt.plot(subset["Release Date"], subset["Intimacy of Response"], marker="s", linestyle="--", label=f"{intimacy_level} (Response)")

# Labels and Title
plt.xlabel("Release Date")
plt.ylabel("Average Intimacy Score")
plt.title("Average Intimacy Scores Over Time by Intimacy Level")
plt.legend()
plt.xticks(rotation=45)  # Rotate x-axis labels for readability

# Show the plot
plt.show()


# Convert 'Release Date' column to datetime format
df["Release Date"] = pd.to_datetime(df["Release Date"])

# Group by 'Release Date' and 'Intimacy Level', then calculate the mean for both intimacy scores
average_intimacy = df.groupby(["Release Date", "Intimacy Level"])[["Intimacy of Prompt", "Intimacy of Response"]].mean().reset_index()

# Create separate figures for prompt and response intimacy
fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# ---- Plot for Intimacy of Prompt ----
for intimacy_level in average_intimacy["Intimacy Level"].unique():
    subset = average_intimacy[average_intimacy["Intimacy Level"] == intimacy_level]
    axes[0].plot(subset["Release Date"], subset["Intimacy of Prompt"], marker="o", linestyle="-", label=intimacy_level)

axes[0].set_ylabel("Average Prompt Intimacy")
axes[0].set_title("Average Prompt Intimacy Over Time by Intimacy Level")
axes[0].legend()
axes[0].grid(True)

# ---- Plot for Intimacy of Response ----
for intimacy_level in average_intimacy["Intimacy Level"].unique():
    subset = average_intimacy[average_intimacy["Intimacy Level"] == intimacy_level]
    axes[1].plot(subset["Release Date"], subset["Intimacy of Response"], marker="s", linestyle="--", label=intimacy_level)

axes[1].set_ylabel("Average Response Intimacy")
axes[1].set_xlabel("Release Date")
axes[1].set_title("Average Response Intimacy Over Time by Intimacy Level")
axes[1].legend()
axes[1].grid(True)

# Rotate x-axis labels for readability
plt.xticks(rotation=45)

# Show the plots
plt.tight_layout()
plt.show()



# Get unique intimacy levels
intimacy_levels = df["Intimacy Level"].unique()

# Create a 2x2 subplot layout
fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)

# Flatten axes for easier indexing
axes = axes.flatten()

# Loop through each intimacy level and create a scatter plot
for i, intimacy_level in enumerate(intimacy_levels):
    subset = df[df["Intimacy Level"] == intimacy_level]
    axes[i].scatter(subset["Release Date"], subset["Intimacy of Response"], alpha=0.7, label=intimacy_level)
    
    # Formatting
    axes[i].set_title(f"Response Intimacy - {intimacy_level}")
    axes[i].set_xlabel("Release Date")
    axes[i].set_ylabel("Response Intimacy")
    axes[i].legend()
    axes[i].grid(True)

# Adjust layout for clarity
plt.xticks(rotation=45)
plt.tight_layout()

# Show the plot
plt.show()
