# Synthetic DNA Sequence Analysis

This project analyzes a synthetic DNA sequence dataset to predict mutation flags and classify sequences into biological classes.

## Installation

To run this project, install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

To run the interactive dashboard:

```bash
streamlit run dashboard.py
```

## Dataset

The dataset (`synthetic_dna_dataset.csv`) contains 3000 synthetic DNA sequences with the following features:

-   `Sample_ID`: Unique identifier for each sample.
-   `Sequence`: The DNA sequence.
-   `GC_Content`: Percentage of Guanine and Cytosine in the sequence.
-   `AT_Content`: Percentage of Adenine and Thymine in the sequence.
-   `Sequence_Length`: Length of the sequence.
-   `Num_A`, `Num_T`, `Num_C`, `Num_G`: Counts of each nucleotide.
-   `kmer_3_freq`: Frequency of 3-mers.
-   `Mutation_Flag`: (Target) 1 if the sequence has a mutation, 0 otherwise.
-   `Class_Label`: (Target) Biological class of the sequence (Bacteria, Virus, Human, Plant).
-   `Disease_Risk`: Disease risk associated with the sequence (Low, Medium, High).

## Files

-   `dashboard.py`: A Streamlit application for interactive data exploration and real-time prediction.
-   `Analysis.ipynb`: Jupyter Notebook with detailed data analysis, model training, and evaluation.
-   `synthetic_dna_dataset.csv`: The dataset used for analysis and modeling.
-   `mutation_flag_rf.pkl`: Pickled Random Forest model for mutation flag prediction.
-   `standard_scaler.pkl`: Pickled StandardScaler for feature scaling.
-   `requirements.txt`: A list of the Python libraries required to run this project.

## Dashboard

The interactive dashboard allows users to:

-   View key performance indicators (KPIs) of the dataset.
-   Explore various visualizations of the data.
-   Upload a CSV file with DNA sequence features to get real-time mutation flag predictions.

## Analysis

The `Analysis.ipynb` notebook covers:

-   Exploratory Data Analysis (EDA).
-   Data visualization.
-   Model training for both mutation flag prediction and class label classification.
-   Model evaluation.

## Model

A Random Forest Classifier is trained to predict the `Mutation_Flag`. The trained model is saved in `mutation_flag_rf.pkl`.

## Contributing

Contributions are welcome! Please feel free to submit a pull request.

## License

This project is licensed under the MIT License.
