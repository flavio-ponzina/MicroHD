import matplotlib.pyplot as plt

# Data
std = [0.0, 0.05, 0.1, 0.2, 0.5]
accuracy = [0.9095574021339417, 0.022450288757681847, 0.0410519577562809, 0.028223220258951187, 0.04233482852578163]

# Creating the plot
plt.scatter(std, accuracy)

# Adding title and labels
plt.title('Accuracy vs Standard Deviation')
plt.xlabel('Standard Deviation (std)')
plt.ylabel('Accuracy')

# Display the plot
plt.show()
