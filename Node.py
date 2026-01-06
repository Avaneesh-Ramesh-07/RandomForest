class Node:
    def __init__(self, data = None):
        # Split criteria (only for internal nodes)
        self.feature_index = None
        self.split_value = None
        self.gini = float('inf')
        
        # Children (None for leaf nodes)
        self.left = None
        self.right = None

        # Leaf Nodes
        self.pred = None
        
        # General Info
        self.data = data
    
    def set_split(self, feature_index: int, split_value: float, gini: float):
        """Set the splitting criteria for this node."""
        self.feature_index = feature_index
        self.split_value = split_value
        self.gini = gini
    
    def is_leaf(self):
        return self.pred is not None
    
    def get_str_data(self):
        if (self.is_leaf()):
            return f"L | Prediction: {self.pred}"
        else:
            return f"I | Idx: {self.feature_index}; Val: {self.split_value}"