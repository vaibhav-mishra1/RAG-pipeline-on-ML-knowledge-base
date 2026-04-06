QA_DATASET = [
    {
        "id": 1,
        "question": "What are the three main types of machine learning?",
        "expected_answer": (
            "The three main types of machine learning are: "
            "1. Supervised Learning, where the model is trained on labeled data; "
            "2. Unsupervised Learning, where the model finds patterns in unlabeled data; "
            "3. Reinforcement Learning, where an agent learns through rewards and penalties."
        ),
        "source_doc": "01_machine_learning_basics.txt",
        "keywords": ["supervised", "unsupervised", "reinforcement", "labeled", "rewards"]
    },
    {
        "id": 2,
        "question": "What is overfitting and how can it be prevented?",
        "expected_answer": (
            "Overfitting happens when a model learns the training data too well and "
            "performs poorly on new data. It can be prevented using regularization "
            "techniques such as L1 (Lasso) and L2 (Ridge) regularization."
        ),
        "source_doc": "01_machine_learning_basics.txt",
        "keywords": ["overfitting", "training", "regularization", "L1", "L2", "lasso", "ridge"]
    },
    {
        "id": 3,
        "question": "How does backpropagation work in neural networks?",
        "expected_answer": (
            "Backpropagation is an algorithm that trains neural networks by computing "
            "the gradients of the loss function with respect to each weight, and then "
            "updating those weights using gradient descent."
        ),
        "source_doc": "02_neural_networks.txt",
        "keywords": ["backpropagation", "gradients", "loss", "weights", "gradient descent"]
    },
    {
        "id": 4,
        "question": "What is the difference between CNNs and RNNs?",
        "expected_answer": (
            "CNNs (Convolutional Neural Networks) are specialized for image data and use "
            "convolution operations to detect spatial features. RNNs (Recurrent Neural Networks) "
            "are designed for sequential data like text and time series, using loops to allow "
            "information to persist across time steps."
        ),
        "source_doc": "02_neural_networks.txt",
        "keywords": ["CNN", "RNN", "image", "sequential", "convolution", "recurrent"]
    },
    {
        "id": 5,
        "question": "What is TF-IDF and how is it used in NLP?",
        "expected_answer": (
            "TF-IDF (Term Frequency-Inverse Document Frequency) is a statistical measure "
            "that evaluates how important a word is in a document relative to a collection "
            "of documents. It was commonly used in traditional NLP for text classification "
            "and information retrieval."
        ),
        "source_doc": "03_nlp_overview.txt",
        "keywords": ["TF-IDF", "term frequency", "inverse document", "word", "importance"]
    },
    {
        "id": 6,
        "question": "What is Retrieval-Augmented Generation (RAG)?",
        "expected_answer": (
            "RAG is a technique that enhances Large Language Models by giving them access "
            "to external documents at inference time. It retrieves relevant chunks based on "
            "the user's query and includes them as context in the prompt, allowing the LLM "
            "to answer questions based on specific knowledge it was never trained on."
        ),
        "source_doc": "05_rag_explained.txt",
        "keywords": ["retrieval", "augmented", "generation", "external", "context", "LLM", "chunks"]
    },
    {
        "id": 7,
        "question": "What are the stages of a RAG pipeline?",
        "expected_answer": (
            "The RAG pipeline has these stages: Document Loading, Chunking (splitting documents "
            "into smaller pieces), Embedding (converting chunks to vectors), Vector Store (storing "
            "embeddings in a database), Retrieval (finding relevant chunks for a query), and "
            "Generation (using an LLM to produce an answer based on retrieved context)."
        ),
        "source_doc": "05_rag_explained.txt",
        "keywords": ["loading", "chunking", "embedding", "vector store", "retrieval", "generation"]
    },
    {
        "id": 8,
        "question": "What is the F1-score and when should you use it?",
        "expected_answer": (
            "The F1-score is the harmonic mean of precision and recall. It should be used "
            "when classes are imbalanced, because accuracy alone can be misleading in such cases."
        ),
        "source_doc": "04_model_evaluation.txt",
        "keywords": ["F1", "precision", "recall", "harmonic mean", "imbalanced"]
    },
    {
        "id": 9,
        "question": "What is k-fold cross-validation?",
        "expected_answer": (
            "K-fold cross-validation is a technique where the dataset is split into k subsets. "
            "The model is trained and evaluated k times, each time using a different subset as "
            "the test set and the remaining data as the training set. It gives a more robust "
            "estimate of model performance than a single train-test split."
        ),
        "source_doc": "04_model_evaluation.txt",
        "keywords": ["k-fold", "cross-validation", "subsets", "training", "test"]
    },
    {
        "id": 10,
        "question": "What is one-hot encoding and when is it used?",
        "expected_answer": (
            "One-hot encoding creates a binary column for each category in a categorical variable. "
            "It is used for nominal data with no natural ordering between categories."
        ),
        "source_doc": "06_feature_engineering.txt",
        "keywords": ["one-hot", "binary", "categorical", "nominal", "encoding"]
    },
    {
        "id": 11,
        "question": "Why is feature scaling important in machine learning?",
        "expected_answer": (
            "Feature scaling is important because distance-based algorithms like SVM and KNN "
            "are sensitive to the scale of input features. Without scaling, features with larger "
            "numeric ranges dominate the distance calculation. Standardization and Min-Max "
            "normalization are two common scaling techniques."
        ),
        "source_doc": "06_feature_engineering.txt",
        "keywords": ["scaling", "distance", "SVM", "KNN", "standardization", "normalization"]
    },
    {
        "id": 12,
        "question": "How does a Random Forest differ from a single Decision Tree?",
        "expected_answer": (
            "A Random Forest is an ensemble of many decision trees trained on random subsets "
            "of data and features. It reduces overfitting by averaging predictions from many "
            "diverse trees, making it more robust than a single decision tree."
        ),
        "source_doc": "07_classical_algorithms.txt",
        "keywords": ["random forest", "ensemble", "decision tree", "overfitting", "diversity"]
    },
    {
        "id": 13,
        "question": "What makes Gradient Boosting different from Random Forest?",
        "expected_answer": (
            "In Gradient Boosting, trees are trained sequentially — each tree corrects the "
            "errors of the previous one. In contrast, Random Forest trains trees in parallel "
            "on random data subsets. Gradient Boosting is often more accurate but slower "
            "and requires careful tuning of hyperparameters."
        ),
        "source_doc": "07_classical_algorithms.txt",
        "keywords": ["gradient boosting", "sequential", "errors", "random forest", "parallel"]
    },
]
