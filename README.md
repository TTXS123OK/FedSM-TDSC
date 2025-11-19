# FedSM: Federated Recommendation Framework for Social Matching

## Overview

FedSM is a Federated Recommendation framework designed to enhance privacy and performance in social matching scenarios. Traditional Federated Recommendation (FR) systems primarily focus on user-side privacy, often neglecting item-side privacy. This oversight can lead to privacy leakage, especially in social matching scenarios where both users and items represent individuals. FedSM addresses this challenge by introducing three key designs:

1. A mathematical method to evaluate privacy performance during model training.
2. A multi-dimensional encryption approach to represent user feature vectors securely.
3. A versatile framework that supports various backbone models, including linear models, deep neural networks, and graph neural networks.

Empirical evaluations on four real-world datasets demonstrate that FedSM not only safeguards user privacy but also significantly improves recommendation performance.

## Datasets

FedSM was evaluated on the following datasets, which were preprocessed to ensure robust and reliable user-user friendship networks:

- **Epinions:** Originating from a consumer review platform, this dataset is widely used in research on social networks, recommendation systems, and trust networks. It includes 75,879 nodes and 405,740 edges. After preprocessing, users with fewer than 60 friends were excluded, resulting in 1,061 users and 63,892 interactions. [Download here](https://snap.stanford.edu/data/soc-Epinions1.html)

- **Yelp:** This dataset, sourced from the Yelp platform, is instrumental in studying social interactions and recommendations. It originally contains 745,788 users and 9,190,945 friendship links. Post-preprocessing, users with fewer than 180 friends were removed, leaving 1,740 users and 289,565 interactions. [Download here](https://www.yelp.com/dataset)

- **Flixster:** A social movie site dataset where users rate films and form friendships, comprising 2,523,386 users and 7,918,801 connections. After filtering out users with fewer than 50 friends, the dataset includes 404 users and 20,342 interactions. [Download here](http://socialcomputing.asu.edu/datasets/Flixster)  
  Note: The Flixster dataset's official website may be somewhat unstable. You can obtain the dataset from the following URL: [Alternative Download](https://figshare.com/articles/dataset/Flixster-dataset_zip/5677741/1)

- **Ciao:** From an online shopping and review platform, this dataset consists of 18,998 users and 114,369 trust links. Users with fewer than 10 friends were excluded, resulting in 3,396 users and 76,212 interactions. [Download here](https://www.kaggle.com/datasets/aravindaraman/ciao-data)

The preprocessing involved setting a threshold $\lambda$ for each dataset to ensure all users had more than $\lambda$ friends, as detailed in the table below:

| Dataset  | $\lambda$   | \#users | \#interactions | Density(\%) |
|----------|-------------|---------|----------------|-------------|
| Epinions | 60          | 1,061   | 63,892         | 11.36       |
| Yelp     | 180         | 1,740   | 289,565        | 19.14       |
| Flixster | 50          | 404     | 20,342         | 24.99       |
| Ciao     | 10          | 3,396   | 76,212         | 1.32        |

## Research Questions (RQs)

The experiments conducted with FedSM aim to address the following research questions:

### RQ1: Privacy Protection

<div align="center">
    <img src="assets/rq1.png" alt="rq1" width="800">
</div>

- **Objective:** Evaluate whether FedSM can effectively safeguard user privacy in social matching scenarios.
- **Method:** Use the privacy factor (PF) to measure privacy protection capabilities. A PF value greater than 0 indicates no privacy leakage.
- **Results:** FedSM demonstrated no privacy leakage across all tested datasets, showcasing its effectiveness in protecting user privacy.

### RQ2: Recommendation Performance

<div align="center">
    <img src="assets/rq2.png" alt="rq2" width="800">
</div>

- **Objective:** Assess the recommendation performance of FedSM across various backbone models.
- **Method:** Compare FedSM with traditional federated recommendation frameworks using metrics like Precision, Recall, and NDCG.
- **Results:** FedSM consistently outperformed traditional methods, achieving significant improvements in recommendation accuracy across all datasets.

### RQ3: Model Training Efficiency

<div align="center">
    <img src="assets/rq3.png" alt="rq3" width="800">
</div>

- **Objective:** Determine the efficiency of FedSM during model training and inference.
- **Method:** Analyze the convergence speed of FedSM compared to traditional frameworks.
- **Results:** FedSM achieved faster convergence, reducing communication rounds and costs, thus enhancing training efficiency.

### RQ4: Robustness and Generalizability

<div align="center">
    <img src="assets/rq4.png" alt="rq4" width="800">
</div>

- **Objective:** Evaluate FedSM's performance under different data distributions and negative sampling ratios.
- **Method:** Test the impact of varying the negative sampling ratio on recommendation accuracy.
- **Results:** FedSM maintained stable and superior accuracy across different ratios, demonstrating robust performance and flexibility.


## Running Method

1. **Install necessary dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Preprocess**

    Please manually download the datasets and put them in the `data` folder.

   ```bash
   python preprocess.py --dataset=xxx --dense=xx > ./xx/preprocess.log
   ```

   For convenience, you can use `bash ciao.sh` to preprocess Ciao dataset, `bash epinions.sh` to preprocess Epinions dataset, `bash flixster.sh` to preprocess Flixster dataset.

3. **Training and Evaluate**
   ```bash
   python train.py --model mf --neg_ratio 4 --top_k 10 --dataset flixster --device cuda:1
   ```

   You can use `python train.py --help` command to view the usage of each parameter. You can also use the `autorun.py` to batch run all the experiments, which allows for automated execution of multiple configurations.

## License

This project is licensed under the terms of the Creative Commons Attribution 4.0 International License. See the [LICENSE](./LICENSE) file for details.
