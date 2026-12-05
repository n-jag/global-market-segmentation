# Explaining Your Project in an Interview

**Golden rule:** tell it as a story of *finding and fixing a mistake*. Interviewers trust candidates who check their own work. Your strongest point is not the model, it is that you caught data leakage in your own earlier results. Say it in your own words; practise out loud until it sounds natural, not memorised.

**Be honest about context.** This is a university (MSc, Essex) project plus a revised portfolio version, not paid professional work. Say so plainly: "my MSc dissertation, which I later audited and rebuilt for my portfolio." Never imply it was a production system.

---

## 1. The 30-second version (the "elevator pitch")

> "For my MSc dissertation I analysed a year of transactions from an online retailer, about half a million order lines. I did two things: segmented its markets and customers with clustering, and built a model to predict whether an order comes from the UK or from abroad. When I revisited the project I found my original 95% accuracy was inflated by data leakage, because customer and order IDs gave away the country. I rebuilt it with customer-grouped validation, and the honest result is an ROC-AUC of about 0.86 on unseen customers. That experience taught me to validate the way the model would really be used."

*Delivery:* slow down on "I found my original 95% accuracy was inflated". Pause after it. That is the hook.

## 2. The 2-minute version (structure: Situation → Task → Action → Result → Lesson)

**Situation (15 s).** "The data was one UK online gift retailer's sales, December 2018 to December 2019. About 90% of orders are domestic, so international sales are a small, imbalanced group."

**Task (15 s).** "Two questions: which markets and customers behave alike, and can you tell an international order from a domestic one from the basket alone?"

**Action (60 s).**
- "I cleaned the data with an audit trail: duplicates, cancellations, missing customers. That left 19,789 orders from 4,718 customers."
- "For segmentation I used K-means on country profiles and on RFM (recency, frequency, monetary) for customers. I chose k with silhouette, Davies-Bouldin and bootstrap stability, not just one score."
- "For prediction I engineered order-level features: price and quantity patterns, pack-size behaviour, and a TF-IDF representation of which products were in the basket."
- "Crucially, I validated with 5-fold cross-validation grouped by customer, plus a held-out set of unseen customers and an out-of-time test."
- "I compared logistic regression, random forest, gradient boosting, XGBoost, LightGBM and others, tuned them, and combined three into an ensemble."

**Result (20 s).** "The ensemble reached ROC-AUC 0.858 with a 95% confidence interval of 0.82 to 0.89, and PR-AUC 0.56 against a base rate of 0.095. On future orders from new customers it was 0.81. For segmentation, 20% of customers, the 'Champions', generate about 64% of revenue."

**Lesson (10 s).** "The biggest lesson was to be suspicious of very good results and to split data the way the model will be used."

## 3. The leakage story (they will probe this, know it cold)

**What happened.** "My first version one-hot encoded CustomerNo and TransactionNo. Each customer and each order belongs to exactly one country, so the IDs were effectively the answer. Because I split rows randomly, 99.9% of test rows belonged to customers already in training."

**How I proved it.** "I ran a 2×2 experiment: IDs on or off, random split or customer-grouped split. With IDs and a customer-grouped split, the model dropped to the 'always predict UK' baseline: accuracy 0.94, no international orders found, ROC-AUC 0.54."

**Honest caveat to volunteer.** "When I re-ran my original pipeline I got 0.999, not the 0.95 in my write-up. The test set composition was identical, but I could not reproduce 0.95 exactly, probably library versions or notebook state. The conclusion does not change."

## 4. Likely questions and good answers

**Why not just use accuracy?**
"About 90.5% of orders are UK, so predicting UK every time scores 90.5% accuracy. I used PR-AUC as the main metric because its baseline equals the prevalence, 0.095, so it shows real skill, and I also reported ROC-AUC, F1, balanced accuracy and MCC."

**Why group the cross-validation by customer?**
"Orders from the same customer are correlated. If one customer's orders are in both train and test, the model can recognise the customer rather than learn general behaviour. Grouping keeps each customer entirely on one side."

**Why did you drop SMOTE?**
"I tested none, class weights and SMOTE inside the pipeline. Ranking quality did not improve and SMOTE actually lowered PR-AUC (XGBoost 0.449 to 0.404). Weighting mainly shifts the decision threshold, so I used class weights and tuned the threshold on out-of-fold predictions."

**Why did PCA not help?**
"PCA maximises variance, not class separation, and tree models gain nothing from rotated axes. It lowered XGBoost's PR-AUC from 0.319 to 0.277. I kept PCA only for visualising clusters."

**Which model was best?**
"LightGBM, XGBoost and logistic regression were within noise of each other, about 0.49 PR-AUC, because fold-to-fold variation was about 0.11. The ensemble was a bit better than most single models, but a paired bootstrap showed it was not significantly better than LightGBM."

**What was the most important feature?**
"Which products were in the basket. Numeric basket statistics alone gave PR-AUC around 0.3; adding product mix lifted it to about 0.49. Next came the share of pack-size quantities, which reflects wholesale buying."

**How did you choose the threshold?**
"I maximised F1 on out-of-fold training predictions, giving 0.61, and never touched the test set for that. In a real setting I would choose it from the business costs of a missed international order versus a false alarm."

**How reliable are your segments?**
"RFM segments were very stable (bootstrap ARI 0.93). Country segments were only moderately stable (0.65 ± 0.33) because there are just 20 eligible countries, some with few customers. I describe them as tendencies, not sharp groups."

**What would you do differently or next?**
"Add customer-history features, set a cost-based threshold, try embeddings for product names, predict individual countries, and monitor for drift. I would also run it on Azure Databricks with Delta Lake and MLflow."

**What were the limitations?**
"One retailer, about one year, only 413 international customers so wide confidence intervals, prices drifting in late 2019, and I cannot claim the results hold for other businesses."

**Is this production-ready?**
"No. It is a validated analysis with a saved model, tests, and reproducible notebooks. Production would need monitoring, retraining, input validation and an API or batch job."

**How does it connect to your Azure/Databricks skills?**
"The steps map directly to a medallion layout: raw CSV as bronze, cleaned lines as silver, order features as gold, with MLflow for tracking. I can move the pipeline onto that stack."

## 5. Tricky or challenging questions

- **"So your original work was wrong?"** → "The headline number was, yes. I treat that as a useful lesson: I now check for leakage first and validate the way the model will be deployed."
- **"Your final F1 is only about 0.52. Isn't that weak?"** → "It is moderate, and I say so. Behaviour of international and UK customers overlaps heavily, and my segmentation shows international customers are not a distinct value tier. The model ranks well (AUC 0.86) but cannot separate them perfectly."
- **"How do you know it will work in future?"** → "I tested on later orders from unseen customers: ROC-AUC 0.81. That is lower than the random-customer test, and that is the number I would quote for deployment."
- **"Why K-means?"** → "Log-scaled RFM data is roughly blob-shaped with thousands of points, and K-means beat Ward and Gaussian mixtures on silhouette and Davies-Bouldin."

## 6. How to say it (delivery tips)

1. **Lead with the answer**, then add detail only if they ask.
2. **Use numbers, but few.** Pick three: 0.94 vs always-UK baseline, ROC-AUC 0.86, 64% of revenue from 20% of customers.
3. **Explain terms in plain English** the first time: "PR-AUC, which measures how well it finds the rare class."
4. **Own the mistake calmly.** No apology, no drama: "I found it, proved it, fixed it."
5. **Say "we" only for team work; here say "I"**, and be accurate about what you did.
6. **Keep each answer under 90 seconds**, then stop and let them steer.
7. **Have the repo ready** to share: README, notebook 02 (leakage audit) and the report are your best evidence.
8. **If you don't know, say so**, then reason aloud ("I haven't used DeLong's test, but I used a paired bootstrap for the same purpose").

## 7. Five numbers to memorise

| Fact | Number |
|---|---|
| Orders / customers | 19,789 / 4,718 |
| International share of orders | 9.5% |
| Original claim vs honest result | 0.95 accuracy → ROC-AUC 0.858 (CI 0.82-0.89) |
| Always-UK accuracy | 0.905 (so accuracy is useless here) |
| Future new-customer ROC-AUC / PR-AUC | 0.806 / 0.435 |

## 8. A one-line close

"The model matters less than the process: I would rather give you an honest 0.86 than an impressive 0.95 that falls apart on real data."
