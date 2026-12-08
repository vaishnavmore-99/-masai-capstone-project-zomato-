# Part C: customer segmentation, anomaly detection and restaurant recommendation

## Task 1: segmentation

The four behavioural columns of `customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) were standardised and clustered with K-Means (10 initialisations, seed 42) for K from 2 to 7. The Dunn index is the smallest distance between points of different clusters divided by the largest distance between two points of the same cluster, computed from this definition for every K.

| K | Within-cluster sum of squares | Dunn index | WSS drop from K-1 |
|---|---|---|---|
| 2 | 3587.0 | 0.1740 | n/a |
| 3 | 900.6 | 0.3342 | 74.9% |
| 4 | 811.8 | 0.0108 | 9.9% |
| 5 | 741.8 | 0.0138 | 8.6% |
| 6 | 702.1 | 0.0282 | 5.3% |
| 7 | 667.2 | 0.0282 | 5.0% |

**Choice of K = 3.** Within-cluster sum of squares: adding a cluster from K=2 to K=3 cuts it by 74.9%, while the next step to K=4 cuts it by only 9.9%, so the curve bends (the elbow) at K=3. Dunn index: it is highest at K=3 (0.3342), which means the clusters are most compact and best separated there. [Rewrite this justification in your own words.]

## Task 2: segment profiles and dimensionality reduction

Profiles for K = 3 (means are of the original, unscaled columns):

| Segment | Business name | Customers | Orders per month | Average order value (INR) | Promo share | Late-night share | Recommended action |
|---|---|---|---|---|---|---|---|
| 0 | High-spend night owls | 338 | 5.08 | 647.3 | 0.150 | 0.402 | Offer late-night premium bundles and make sure enough riders are rostered after 10 pm, since this group orders big and late. |
| 1 | Occasional budget orderers | 842 | 3.06 | 280.6 | 0.101 | 0.054 | Send a win-back nudge such as free delivery on the next order after 14 days of inactivity to raise their order frequency. |
| 2 | Frequent promo-driven regulars | 620 | 9.01 | 421.3 | 0.451 | 0.097 | Replace blanket coupons with a loyalty or subscription tier that rewards order frequency, so margin is not given away on orders they would place anyway. |

[Rewrite the business names and actions in your own words.]

**PCA on the four standardised features, explained-variance ratio per component:**

| Component | Explained variance ratio | Cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios sum to 1.000000. **3 components** are needed to keep 95 percent of the variance.

**Two-dimensional PCA coordinates of each cluster centroid:**

| Segment | PC1 | PC2 |
|---|---|---|
| 0 (High-spend night owls) | +1.434 | +2.230 |
| 1 (Occasional budget orderers) | -1.511 | +0.040 |
| 2 (Frequent promo-driven regulars) | +1.270 | -1.270 |

**A limitation of PCA for these data (two sentences, rewrite in your own words):** [PCA keeps directions of largest variance, not directions that separate segments, and each component mixes all four columns, so the axes have no direct business meaning. With only four features the two-dimensional view also hides part of the variance, so clusters can overlap in the plot even when they are well separated in the full space.]

## Task 3: anomaly detection with three methods

Cleaned orders: 11,960 (training and test files together; missing numeric values filled with the median). `anomaly_truth.csv` marks 120 abnormal baskets present in these orders. (a) flags an absolute z-score above 3 for `order_value_inr`; (b) flags values outside Q1 - 1.5 IQR and Q3 + 1.5 IQR (fences -584 to 2052 INR); (c) is an isolation forest (contamination 0.01, seed 42, 100 trees) on `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`.

| Method | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| (a) z-score on order_value_inr (abs z > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule on order_value_inr (1.5 x IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## Task 4: sensitivity and limits

The isolation forest was rerun with three contamination settings (seed 42, same five features):

| Contamination | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Evidence for the z-score question: skewness of `order_value_inr` is 10.46 (0.68 after a log transform), and the standard deviation is 2721 with the abnormal baskets but 432 without them.

**Which method to deploy (100 words; draft, rewrite in your own words, at most 120 words):**

Deploy the z-score rule. In my table it has the highest F1 (1.000: 120 of the 120 abnormal baskets found with 0 false alarms), against 0.870 for the IQR rule and 0.975 for the isolation forest, and it needs no contamination setting, whose wrong value cuts the forest's F1 to 0.667. The z-score failure conditions are present here: `order_value_inr` is strongly skewed (skewness 10.46) and the extreme baskets inflate the standard deviation 6.3 times (2721 against 432), lifting the limit to 9183 INR. It still works only because every abnormal basket is above 14264 INR; milder anomalies would be masked.

## Task 5: item-based collaborative filtering

`interactions.csv` holds 19,694 ratings from 3,000 users on 80 restaurants. The user-restaurant matrix has 240,000 cells, so its **sparsity is 0.9179** (91.8% of cells are empty); a user rates 6.6 restaurants on average and a restaurant receives 246 ratings.

**Method.** 20 percent of the ratings were held out at random (seed 42). From the remaining 80 percent the user-restaurant matrix was built and each user's ratings were mean-centred (the user's mean over their training ratings); an unrated entry counts as 0. Item-item cosine similarity was computed between the mean-centred restaurant columns. **Neighbour rule:** to predict user u's rating for restaurant i, take the restaurants u rated in the training data that have positive similarity to i, keep the (at most) 10 with the highest similarity (ties broken by smaller `restaurant_id`), and predict u's mean plus the sum of (similarity times u's centred rating) divided by the sum of the absolute similarities of those neighbours. If u has no neighbour with positive similarity, predict u's mean; if u has no training rating at all, predict the global training mean.

**Test RMSE on the held-out ratings:**

| Predictor | Test RMSE |
|---|---|
| (i) Global training mean | 1.1751 |
| (ii) Item-based collaborative filtering | 1.0055 |

The item-based predictor is lower (1.0055 against 1.1751). [Give one reason grounded in the sparsity figure, in your own words. Draft: although 91.8% of the matrix is empty, each restaurant still has about 246 ratings, so enough users rated both a target restaurant and others to find reliable neighbours, and starting from each user's own mean removes the strong differences between generous and strict raters.]

**Top-5 recommendations after refitting on all ratings** (restaurants the user has not rated anywhere in `interactions.csv`; ordered by predicted rating rounded to 6 decimals, ties broken by smaller `restaurant_id`):

| User | Ratings given | User mean | Top-5 restaurants (predicted rating) |
|---|---|---|---|
| 1 | 7 | 2.1429 | 71 (2.4691), 58 (2.3439), 56 (2.2886), 46 (2.2824), 6 (2.2787) |
| 2 | 6 | 3.0000 | 42 (4.7815), 68 (4.7236), 10 (4.6988), 8 (4.6801), 59 (4.6446) |
| 3 | 3 | 2.6667 | 1 (4.0000), 11 (4.0000), 12 (4.0000), 13 (4.0000), 14 (4.0000) |

User 3 has only 3 ratings, so many restaurants share the same single positive-similarity neighbour and receive an identical predicted rating (21 restaurants tie at 4.0000); the tie-break rule (smaller `restaurant_id`) then decides the list.
