import csv
import math
import random
import statistics

# 🔥 Log Probability (prevents underflow)
def cal_probability(x, mean, stdev):
    if stdev == 0:
        return 0
    exponent = -((x - mean) ** 2) / (2 * stdev ** 2)
    return exponent - math.log(math.sqrt(2 * math.pi) * stdev)

def run_model():
    dataset = []

    with open('lab5.csv') as csvfile:
        lines = csv.reader(csvfile)
        for row in lines:
            dataset.append([float(attr) for attr in row])

    # 🔀 Add small noise (important for variation)
    for row in dataset:
        for i in range(len(row)-1):
            row[i] += random.uniform(-3, 3)

    dataset_size = len(dataset)
    train_size = int(0.6 * dataset_size)

    X_train = []
    X_test = dataset.copy()

    training_indexes = random.sample(range(dataset_size), train_size)

    for i in training_indexes:
        X_train.append(dataset[i])
        X_test.remove(dataset[i])

    classes = {}

    for samples in X_train:
        label = int(samples[-1])
        if label not in classes:
            classes[label] = []
        classes[label].append(samples)

    summaries = {}

    for classValue, training_data in classes.items():
        summary = []
        for attribute in zip(*training_data):
            if len(attribute) > 1:
                summary.append((statistics.mean(attribute), statistics.stdev(attribute)))
            else:
                summary.append((attribute[0], 1))
        del summary[-1]
        summaries[classValue] = summary

    predictions = []

    for row in X_test:
        probabilities = {}

        for classValue, classSummary in summaries.items():
            probabilities[classValue] = 0

            for i, attr in enumerate(classSummary):
                probabilities[classValue] += cal_probability(row[i], attr[0], attr[1])

        best_label = max(probabilities, key=probabilities.get)
        predictions.append(best_label)

    correct = sum(1 for i in range(len(X_test)) if X_test[i][-1] == predictions[i])

    return (correct / len(X_test)) * 100


# 🔥 RUN 100 TIMES
accuracies = []

for i in range(100):
    acc = run_model()
    accuracies.append(acc)

# SAVE RESULTS
with open('accuracy_results.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Run", "Accuracy"])
    for i, acc in enumerate(accuracies):
        writer.writerow([i+1, acc])

print("Done! Accuracies saved to accuracy_results.csv")

print("Average Accuracy:", sum(accuracies)/len(accuracies))
print("Max Accuracy:", max(accuracies))
print("Min Accuracy:", min(accuracies))
