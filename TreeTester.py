from DecisionTree import DecisionTree
from RandomForest import RandomForest
import pandas as pd

def decision_tree_tests(train_df, test_df):
    tree = DecisionTree(train_df.to_numpy().tolist(), 2)
    tree.build()

    test_list = test_df.to_numpy().tolist()

    num_correct = 0
    for test_sample in test_list:
        prediction = tree.predict(test_sample)
        if (test_sample[-1] == prediction):
            num_correct += 1
        else:
            print(f"Actual: {test_sample}")
            print(f"Predicted: {prediction}")
    
    print(f"Score: {num_correct} / {len(test_list)}\n")

    tree.print_tree()

def random_forest_tests(train_df, test_df):
    forest = RandomForest(data = train_df.to_numpy().tolist(), num_feat = 3, num_trees = 30)
    test_list = test_df.to_numpy().tolist()

    num_correct = 0
    for test_sample in test_list:
        prediction = forest.predict(test_sample)
        if (test_sample[-1] == prediction):
            num_correct += 1
        else:
            print(f"Actual: {test_sample}")
            print(f"Predicted: {prediction}")

    print(f"Score: {num_correct} / {len(test_list)}\n")


if (__name__ == '__main__'):
    data_df = pd.read_csv("data/iris.csv")
    train_df = data_df.sample(frac=0.8, random_state=42)

    # Create testing set with remaining data
    test_df = data_df.drop(train_df.index)

    # decision_tree_tests(train_df, test_df)
    random_forest_tests(train_df, test_df)