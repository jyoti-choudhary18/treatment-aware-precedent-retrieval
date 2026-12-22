# Error analysis (test, 626 queries)

Text system: `S2_full_Hybrid (B1)`; citation system: `S2_full_Doc+Anchor BM25`.

## nDCG@10 by whether the relevant precedents were cited in train

| Bucket | Queries | S2_full_BM25 | S2_full_Hybrid (B1) | S2_full_CiteKNN(K=1) | S2_full_Doc+Anchor BM25 |
|---|---|---|---|---|---|
| All relevant cited in train | 448 | 0.505 | 0.317 | 0.573 | 0.590 |
| Some cited | 110 | 0.530 | 0.315 | 0.445 | 0.530 |
| None cited (cold start) | 68 | 0.473 | 0.345 | 0.258 | 0.447 |

## nDCG@10 by number of relevant precedents

| Bucket | Queries | S2_full_BM25 | S2_full_Hybrid (B1) | S2_full_CiteKNN(K=1) | S2_full_Doc+Anchor BM25 |
|---|---|---|---|---|---|
| 1 | 208 | 0.491 | 0.322 | 0.389 | 0.495 |
| 2-3 | 292 | 0.525 | 0.342 | 0.589 | 0.597 |
| 4-7 | 105 | 0.486 | 0.267 | 0.562 | 0.620 |
| 8+ | 21 | 0.480 | 0.255 | 0.522 | 0.518 |

Citation system better on 388 queries, worse on 80, tied on 158.

## Citation signals help most

**Smt. Yamini S. Bhagwanji v. Union Of India & Ors, 2020** (2011-07-27), 1 relevant, 1 of them cited in train; nDCG@10 text 0.000 vs citation 1.000

  Text system top 5:
    1. [miss] 
    2. [miss] Central Bank Of India v. State Of Kerala & Ors, 2020
    3. [miss] 
    4. [miss] R. Venkatakrishnan v. Central Bureau Of Investigation, 2020
    5. [miss] Allahabad Bank v. Canara Bank & Another, 2020
  Citation system top 5:
    1. [**HIT**] Attorney General For India v. Amratlal Prajivandas, 2019
    2. [miss] Shri Ram Krishna Dalmia v. Shri Justice S. R. Tendolkar, 2019
    3. [miss] The State Of West Bengal v. Anwar Ali Sarkar, 2019
    4. [miss] C.B. Gautam v. Union Of India & Ors, 2019
    5. [miss] 1. Mrs. Kailash Suneja (C.W. No v. Appropriate Authority, 2019

**State v. Lachman Kevalram Ahuja, 2019** (1955-01-06), 1 relevant, 1 of them cited in train; nDCG@10 text 0.000 vs citation 1.000

  Text system top 5:
    1. [miss] Santa Singh v. State Of Punjab, 2019
    2. [miss] Machhi Singh & Others v. State Of Punjab, 2019
    3. [miss] Bachan Singh v. State Of Punjab, 2019
    4. [miss] Pranab Kumar Mitra v. The State Of West Bengal, 2019
    5. [miss] Rajendra Prasad Etc. Etc v. State Of Uttar Pradesh, 2019
  Citation system top 5:
    1. [**HIT**] Dalip Singh & Others v. State Of Punjab, 2019
    2. [miss] Bachan Singh Etc. Etc v. State Of Punjab Etc. Etc, 2019
    3. [miss] U.J.S. Chopra v. State Of Bombay, 2019
    4. [miss] Bachan Singh, Sher Singh & Anr v. State Of Punjab & Ors, 2019
    5. [miss] Jai Dev v. The State Of Punjab( & Connected, 2019

**Union Of India v. Railway Claims Tribunal, 2020** (2018-09-17), 4 relevant, 4 of them cited in train; nDCG@10 text 0.000 vs citation 1.000

  Text system top 5:
    1. [miss] Kunhayammed & Ors v. State Of Kerala & Anr, 2020
    2. [miss] 
    3. [miss] Grindlays Bank Ltd v. Central Government Industrial, 2019
    4. [miss] Mostt. Simrikhia v. Smt. Dolley Mukherjee @ Smt, 2019
    5. [miss] 
  Citation system top 5:
    1. [**HIT**] Katla Prashanthi W/O. Shanker @ v. Dudapaka Shoba, W/O Shanker & 9, 2020
    2. [**HIT**] Union Of India v. Prabhakaran Vijaya Kumar & Ors, 2020
    3. [**HIT**] Dr. K. L. Narayana v. The Special Tribunal Under A.P, 2020
    4. [**HIT**] Syed Yakoob v. K.S. Radhakrishnan & Others, 2019
    5. [miss] Ajit Kumar Rath v. State Of Orissa & Ors, 2019

## Citation signals hurt most

**M/S Vividh Marbles Pvt. Ltd v. Commercial Tax Officer, 2020** (2007-02-23), 1 relevant, 0 of them cited in train; nDCG@10 text 1.000 vs citation 0.000

  Text system top 5:
    1. [**HIT**] Shree Digvijay Cement Co. Ltd. v. State Of Rajasthan & Ors, 2019
    2. [miss] M/S Motilal Padampat Sugar Mills v. State Of Uttar Pradesh & Ors, 2019
    3. [miss] 
    4. [miss] 
    5. [miss] Government Of India & Ors v. Indian Tobacco Association, 2020
  Citation system top 5:
    1. [miss] State Of M.P v. Sheetla Sahai & Ors, 2020
    2. [miss] Maksud Saiyed v. State Of Gujarat & Ors, 2020
    3. [miss] 
    4. [miss] P.T. Munichikkanna Reddy & Ors v. Revamma & Ors, 2020
    5. [miss] 

**Maharashtra State Road Transport v. Tulshiram Dhondiram Pawar, 2020** (2016-06-15), 1 relevant, 1 of them cited in train; nDCG@10 text 1.000 vs citation 0.000

  Text system top 5:
    1. [**HIT**] N. Balakrishnan v. M. Krishnamurthy, 2019
    2. [miss] M.K. Prasad v. P.Arumugam, 2020
    3. [miss] State Of Haryana v. Chandra Mani & Ors, 2019
    4. [miss] State Of Nagaland v. Lipok Ao & Ors, 2020
    5. [miss] Capt.M. Paul Anthony v. Bharat Gold Mines Ltd. & Anr, 2019
  Citation system top 5:
    1. [miss] Depot Manager, Andhra Pradesh v. Mohd. Yousuf Miya Etc, 2019
    2. [miss] G.M. Tank v. State Of Gujarat & Anr, 2020
    3. [miss] Noida Entrepreneurs Assn v. Noida & Ors, 2020
    4. [miss] Nelson Motis v. Union Of India & Another, 2019
    5. [miss] Kusheshwar Dubey v. Bharat Coking Coal Ltd. & Ors, 2019

**Venkatesh Narasimhan v. Vilasini Venkatesh, 2020** (2016-03-11), 2 relevant, 1 of them cited in train; nDCG@10 text 0.877 vs citation 0.000

  Text system top 5:
    1. [**HIT**] The Associated Cement Co. Ltd v. Keshvanand, 2019
    2. [miss] M/S Aster Publishing v. Sh. Niwas Aggarwal & Ors, 2020
    3. [miss] Dalip Singh v. State Of U.P. & Ors, 2020
    4. [**HIT**] Shri Amit Sundra S/O Shri Satish v. Ms. Sheetal Khanna W/O Shri Amit, 2020
    5. [miss] Inderjit Singh Grewal v. State Of Punjab & Anr, 2020
  Citation system top 5:
    1. [miss] Noida Entrepreneurs Assn v. Noida & Ors, 2020
    2. [miss] Inderjit Singh Grewal v. State Of Punjab & Anr, 2020
    3. [miss] Japani Sahoo v. Chandra Sekhar Mohanty, 2020
    4. [miss] M/S. Skipper Beverages Pvt. Ltd v. State, 2020
    5. [miss] Madhu Limaye v. The State Of Maharashtra, 2019

