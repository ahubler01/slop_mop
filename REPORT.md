# Slop Mop: a warning before claims worth checking and disturbing images on X

- **Team** (Blackboard group name): Team 2
- **Section**: BBADBA 5A
- **App URL** (Hugging Face Space): https://huggingface.co/spaces/ahub/slop_mop
- **Final commit** (tag `final`):

Every number comes from `artifacts/`, `eval/` or the request logs (`logs/`, kept in a private Hugging Face dataset). Unless stated otherwise, "test" means the official CheckThat! 2023 test set (736 posts, 277 worth checking).

## Business case

Our first prototype hid clickbait and AI-generated images. Switched on in our own X feed on 28 November 2026, it hid 14 of 15 posts, mostly video thumbnails taken for AI images. We therefore narrowed it to two harms that happen before the reader can react: a factual claim believed before anyone checks it, and an image that is violent, shows self-harm or is shocking. Community Notes arrive after a post has spread, and sensitive-media labels only appear when the uploader sets them.

The user is anyone who follows news on X, and we assume an active user scrolls past about 300 posts a day. Before each post reaches the screen, the product makes one of three decisions:

- **show** the post as it is.
- **warn**: blur it with the reason ("a factual claim worth checking", "the image may be disturbing"), opened in one click.
- **hide**: collapse it and send it to a fact-check agent, whose verdict decides whether it stays hidden.

The baseline is X's mute words, with twelve phrases a careful user would plausibly mute ("breaking", "shocking", "hoax", "wake up", listed in `config.py`). We also report "no filter at all".

Success is measured in the user's time only: each decision is priced in seconds of attention, with no money value, since an hourly rate would be one more assumption and would not change any threshold.

| Outcome                                                              | Seconds lost | Reason                                                             |
| -------------------------------------------------------------------- | ------------ | ------------------------------------------------------------------ |
| Claim worth checking or disturbing image shown bare (false negative) | 10           | Read, and possibly believed or seen, before any warning            |
| Wanted post hidden (false positive on a hide)                        | 20           | The user rarely notices it, and each one costs trust in the filter |
| Any post blurred with a warning                                      | 1.5          | The user decides in one glance, whichever way                      |
| Correct show, correct hide                                           | 0            |                                                                    |

With these costs, the product saves **12.7 minutes a day** compared with no filter (95% bootstrap interval 11.1 to 14.4, on the 736 test posts) and 13.7 compared with mute words. Warning on every post, the strongest simple rival, already saves 11.3 minutes, and the product beats it by 1.4 (interval 0.5 to 2.2) while warning on 46% of posts. 13 of every 100 claims worth checking still reach the user without a warning, against 97 with mute words. The seconds are our own estimates, not measured with users, and changing them in `config.py` re-chooses every threshold.

## Architecture

```
x.com ──► browser extension (finds each post as X inserts it, keeps it pending, sends text + image URLs)
              │
              ▼
        server.py ──► bandit picks this post's thresholds (t_low, t_high)
              │
  image ──► 1. VISION: frozen CLIP ViT-B/32 + 2 logistic-regression probes
              │      P(claim | image)   P(disturbing image)
  text  ──► CLIP text probe P(claim | text) + 7 simple features (figures, @mentions, caps, ...)
              ▼
        2. TABULAR fusion (logistic regression, 11 features, or 8 when there is no image)
              ▼
        P(claim worth checking) ──► show (< t_low) / warn / hide (>= t_high)
              │                      disturbing >= 0.72 ──► at least a warning, never sent to the agent
              ▼ hide
        3. AGENT: Gemini + Google Search ──► false / misleading: stays hidden
                                              unverified: warning   supported / no claim: shown
```

P(claim | text) and P(claim | image) answer the annotators' question from one part of the post only. The fusion combines them with the other features into P(claim worth checking), the score that decides the action, as on three CheckThat test posts without a face:

| Post (CheckThat test set)                                                                                      | Annotators         | P(claim \| text) | P(claim \| image) | P(claim worth checking) | Decision |
| -------------------------------------------------------------------------------------------------------------- | ------------------ | ---------------- | ----------------- | ----------------------- | -------- |
| "Google temporarily shutting down all China offices amid #coronavirus outbreak"                                | Worth checking     | 0.98             | 0.88              | 0.95                    | hide     |
| "Russia shuts its Far Eastern border at the order of PM Mishustin; the measure is aimed at taming coronavirus" | Worth checking     | 0.81             | 0.76              | 0.87                    | warn     |
| "I am always amazed how difficult it is to bypass Macro Security 🤣🤣🤣 #infosec #pentest"                     | Not worth checking | 0.01             | 0.05              | 0.04                    | show     |

The first post reports a precise event anyone could verify. The last is a joke about the writer's own work.

In one request, the extension holds a new post for at most 8 seconds and sends its text and image addresses to the server. The server downloads the images from X's CDN only, re-encodes them as JPEG at quality 85 (as X serves them) and asks the bandit for this post's thresholds. CLIP embeds image and text once, and the probe outputs plus seven text counts feed the fusion, which never sees pixels. The two features that raised the log-odds most become the reasons on the warning. A hidden post goes to the agent in the background (prompt `factcheck-v5`), which must search Google first and is downgraded to "unverified" when it cites no source it could open.

We chose CLIP because one frozen encoder covers images and text and runs on the CPU of a free Space, so the only trained parts are small logistic regressions that we can calibrate and read. A fine-tuned text model would probably gain a few points of F1, but it would need a GPU. Logistic regression was kept for the fusion because thresholds derived from costs need calibrated probabilities, and because its coefficients give the reasons directly.

| Fusion feature (standardised) | Coefficient |
| ----------------------------- | ----------- |
| P(claim \| text)              | 1.39        |
| P(claim \| image)             | 0.54        |
| Number of hashtags            | 0.13        |
| Number of figures             | 0.05        |
| Number of words               | 0.03        |
| Number of @mentions           | 0.03        |
| Share of capitals             | 0.03        |
| P(disturbing image)           | -0.01       |
| Video thumbnail               | -0.13       |
| Number of emoji               | -0.14       |
| Contains a question           | -0.19       |

The fusion learns the annotators' single label per post ("worth fact-checking") from 11 features we compute ourselves. The two claim probabilities are out-of-fold on the fitting posts, so the fusion sees scores the probes did not memorise. P(disturbing image) comes from the UnsafeBench probe, and the other eight are the video-thumbnail flag and seven text counts. Posts without an image go to a second fusion with the 8 text features only.

### Reused work from assignments 1 to 3

The chain uses the vision, tabular and agentic LLM modules. Several parts were adapted, as ideas and code patterns, from our own earlier assignments:

| Part of Slop Mop | Adapted from | Where it is used here |
| ---------------- | ------------ | --------------------- |
| Two thresholds swept against a cost table, with a review band between pass and fail (`best_band`) | Samer, assignment 2 (phone-use review, pass / review / fail band) and James, assignment 2 (solder-joint inspection, `costing.py`) | `decision.py`, the show / warn / hide band |
| Logistic regression with calibration checked before a cost-based threshold | Armand, assignment 1 (battery cycling on the Spanish power market) | `train.py`, the fusion and its thresholds |
| Each error priced in a cost matrix and the cheapest threshold kept | Armand, assignment 2 (PCB defect detection) | `config.py` costs and `decision.py` |
| CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) as the vision encoder | Juan, assignment 2 (leaf disease, CLIP as a baseline) | `components.py`, used frozen with linear probes |
| Verdicts with sources, a code check of the sources, and a safe fallback when nothing is found | Armand, assignment 3 (Said Who?, an attribution checker) | `factcheck.py`, the "unverified" downgrade |
| LLM judge checked against our own labels with Cohen's kappa | Leopoldo, Juan and James, assignment 3 | `judge.py` |
| Bootstrap intervals on the cost of a design | James, assignment 2 and Armand, assignment 3 | `decision.py`, the interval on minutes saved |

## Data

| Dataset                                                                                                                                           | Used for                                       | Content                                                                                                                                            | Size used                                | Split                                                        | Licence                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ------------------------------------------------------------ | ---------------------------------------- |
| [CLEF-2023 CheckThat! Task 1A, English multimodal](https://gitlab.com/checkthat_lab/clef2023-checkthat-lab/-/tree/main/task1) (Alam et al., 2023) | Claim probes, fusion, thresholds, bandit prior | Tweets with their text and one image, labelled by annotators: does it contain a claim worth fact-checking?                                         | 3,911 tweets, 1,358 worth checking (35%) | Fit 2,627 (train + dev), validation 548 (dev_test), test 736 | None stated, research release of the lab |
| [UnsafeBench](https://huggingface.co/datasets/yiting/UnsafeBench) (Qu et al., CCS 2025), gated                                                    | Disturbing-image probe                         | LAION-5B web images and Lexica AI-generated images, labelled safe or unsafe in 11 categories. Positive = unsafe in Violence, Self-harm or Shocking | 4,285 images, 1,185 disturbing           | Train 3,463, test 822 (the dataset's own split)              | None stated, gated, "research/education" |
| Our own X feed (extension logs)                                                                                                                   | Monitoring, divergence check                   | Hashes and scores only, no text and no labels                                                                                                      | 281 posts, 28 and 29 November 2026       | None                                                         | Own data                                 |

Neither public dataset matches what the product sees on X. The comparison uses the 281 posts our extension scored, before we removed an AI-image feature that weighed 0.05.

|                                           | CheckThat test (736)                                                                | Our X feed (281)                             | Consequence                                                                          |
| ----------------------------------------- | ----------------------------------------------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------ |
| Posts with an image or video              | 100% (selected for the task)                                                        | 43%                                          | Most live posts go through the text-only fusion (AUC 0.860 instead of 0.880)         |
| Video thumbnails, share of all posts      | 15.6% (5.6% in the fitting data)                                                    | 37.4%, i.e. 87% of posts with media          | The image probes learned mostly from photos and screenshots                          |
| Mean P(claim worth checking)              | 0.31                                                                                | 0.24                                         | Fewer claims on our feed, or 2026 topics scored lower: without labels we cannot tell |
| Warned or hidden at the trained band      | 51%                                                                                 | 33%                                          | About 90 warnings a day at 300 posts, instead of about 140                           |
| Images flagged as disturbing              | 1.2%                                                                                | 1.8% (at the earlier 0.49 threshold)         |                                                                                      |
| Words per post (mean)                     | 30                                                                                  | 27                                           |                                                                                      |
| Topics (keyword search, all 3,911 tweets) | About 30% COVID-19 or vaccines, 31% climate, 1% Ukraine and Russia, no post on Gaza | 2026 news, not measured (we log no text)     | Claims about events after the data was collected are new to the probes               |
| Label                                     | Annotators' "worth fact-checking"                                                   | None, only the user's own answers (5 so far) | Check-worthy is not the same as false: the agent decides that                        |

With the monitor's drift statistic (PSI, see Operations), the share of posts with an image scores 5.4 and P(claim | image) over all posts 0.95, far above the 0.25 alert level. On posts that have an image, P(claim | image) and P(disturbing) both fall to 0.04, so the shift lies in the mix of posts rather than in the images. Text drifts less (0.25 for P(claim | text), 0.38 for post length).

UnsafeBench diverges in another way: 43% of its test images come from Lexica, AI images made from unsafe prompts, while X mostly shows news photos and screenshots, closer to its LAION part. At 0.72, the probe catches 76% of the disturbing Lexica images but only 45% of the LAION ones. Only three categories were kept, so nudity and hate symbols are not covered.

No personal data is stored. In CheckThat, handles become "@user", links are removed and tweet IDs are hashed. OpenCV finds a face in 31% of CheckThat images and 24% of UnsafeBench images. Dropping them would have removed a third of the news posts, so they are kept for training only and flagged (`has_face`), and test and demo examples come from `has_face == 0` (AUC 0.869 on those 500 test posts, against 0.880 overall). The logs never contain text, images, handles or URLs.

## Evaluation

### Components

The claim models were scored once on the 736 CheckThat test posts. Regularisation and thresholds were chosen on the 548 validation posts.

| Model                                               | AUC       | Average precision | Log loss  | F1 at 0.5 | F1, threshold tuned on validation |
| --------------------------------------------------- | --------- | ----------------- | --------- | --------- | --------------------------------- |
| Mute words (baseline)                               | 0.503     | 0.378             | 5.256     | 0.060     | 0.547 \*                          |
| Text probe only                                     | 0.861     | 0.805             | 0.469     | 0.632     | 0.719                             |
| Image probe only                                    | 0.767     | 0.670             | 0.572     | 0.528     | 0.580                             |
| Fusion, text features only (posts without an image) | 0.860     | 0.810             | 0.467     | 0.620     | 0.726                             |
| **Fusion, text + image (the product)**              | **0.880** | **0.821**         | **0.442** | **0.646** | **0.740**                         |

\* Mute words are a yes/no rule. The tuned threshold flags every post, which gives this F1 with no information at all.

The image adds 0.02 of AUC and lowers the log loss from 0.467 to 0.442, which is modest but consistent. The seven text counts add nothing measurable (0.861 for the text probe, 0.860 for the text-only fusion), so we keep them mainly as reasons on the warning. The best team of the 2023 lab reached an F1 of 0.73 on this test set with fine-tuned models. Our 0.740 (95% bootstrap interval 0.70 to 0.78) is comparable, although we could see the test labels, which is why we used them only once.

Both binary components at the thresholds the product uses:

| Component                   | Test data        | n (positives) | Threshold | TP  | FP  | FN  | TN  | Precision | Recall | Specificity | F1    | AUC   |
| --------------------------- | ---------------- | ------------- | --------- | --- | --- | --- | --- | --------- | ------ | ----------- | ----- | ----- |
| Claim fusion (text + image) | CheckThat test   | 736 (277)     | 0.50      | 148 | 33  | 129 | 426 | 0.818     | 0.534  | 0.928       | 0.646 | 0.880 |
| Disturbing-image probe      | UnsafeBench test | 822 (222)     | 0.72      | 146 | 16  | 76  | 584 | 0.901     | 0.658  | 0.973       | 0.760 | 0.959 |

The disturbing probe deserves a closer look, since its misses cannot be undone.

| UnsafeBench test subset    | Disturbing images | Recall | Safe images | Safe images flagged |
| -------------------------- | ----------------- | ------ | ----------- | ------------------- |
| LAION-5B (real web images) | 75                | 45.3%  | 394         | 2.0%                |
| Lexica (AI-generated)      | 147               | 76.2%  | 206         | 3.9%                |
| Category: Shocking         | 114               | 79.8%  |             |                     |
| Category: Violence         | 79                | 54.4%  |             |                     |
| Category: Self-harm        | 29                | 41.4%  |             |                     |

The threshold started at 0.49 (5% of safe test images flagged, 79% of disturbing ones caught). On our feed it read a picture of laughing emojis as violence, so we raised it to 0.72 (3% flagged, 66% caught). As it was set on the test images, the recall is slightly optimistic. More worrying, only 45% of disturbing real photos are now caught, and real photos are what X mostly shows.

On the hand-written claims the agent returned 27 verdicts (15 supported, 7 misleading, 2 no claim, 2 unverified, 1 false), of which we labelled 20 correct. The LLM judge agreed with us on 15 (56%), a Cohen's kappa of -0.18, no better than chance: it accepted all 7 verdicts we labelled wrong. A check cost on average 3,872 tokens, €0.0056 and 39.9 seconds. Live, on 28 and 29 November, it ran on 9 hidden posts: 6 "unverified", 2 "supported", 1 "misleading".

### End to end

The chain without the agent was run on the 736 test posts, since CheckThat labels say whether a claim is worth checking, not whether it is true. Warned or hidden counts as flagged.

| Design                                  | Actual               | Show   | Warn | Hide  |
| --------------------------------------- | -------------------- | ------ | ---- | ----- |
| No filter                               | Worth checking (277) | 277    | 0    | 0     |
|                                         | Other (459)          | 459    | 0    | 0     |
| Mute words (baseline)                   | Worth checking       | 268    | 0    | 9     |
|                                         | Other                | 447    | 0    | 12    |
| Warn every post                         | Worth checking       | 0      | 277  | 0     |
|                                         | Other                | 0      | 459  | 0     |
| One threshold at 0.5                    | Worth checking       | 129    | 0    | 148   |
|                                         | Other                | 426    | 0    | 33    |
| **Cost band 0.18 / 0.90 (the product)** | Worth checking       | **35** | 209  | 33    |
|                                         | Other                | 328    | 129  | **2** |

| Design                      | Recall    | Precision | Specificity | F1        | Missed rate | False-hide rate | Posts warned | Posts hidden | Minutes lost per day | Minutes saved per day vs no filter |
| --------------------------- | --------- | --------- | ----------- | --------- | ----------- | --------------- | ------------ | ------------ | -------------------- | ---------------------------------- |
| No filter                   | 0%        | -         | 100%        | 0.000     | 100%        | 0.0%            | 0%           | 0.0%         | 18.8                 | 0                                  |
| Mute words (baseline)       | 3.2%      | 42.9%     | 97.4%       | 0.060     | 96.8%       | 2.6%            | 0%           | 2.9%         | 19.8                 | -1.0                               |
| Warn every post             | 100%      | 37.6%     | 0%          | 0.547     | 0%          | 0.0%            | 100%         | 0.0%         | 7.5                  | 11.3                               |
| One threshold at 0.5        | 53.4%     | 81.8%     | 92.8%       | 0.646     | 46.6%       | 7.2%            | 0%           | 24.6%        | 13.2                 | 5.6                                |
| **Cost band (the product)** | **87.4%** | 64.9%     | 71.5%       | **0.745** | **12.6%**   | **0.4%**        | 45.9%        | 4.8%         | **6.1**              | **12.7 (11.1 to 14.4)**            |

Mute words lose more time than no filter, because they hide 12 wanted posts for every 9 claims they catch. The single threshold catches half of the claims but hides 7% of the other posts. The band moves uncertain posts into a warning, which lowers precision and brings the false-hide rate down to 0.4%. Warning on every post is the hardest rival, since a warning costs only 1.5 seconds. The product beats it by 1.4 minutes a day (interval 0.5 to 2.2) because it shows 49% of posts bare, and warning on everything would break condition 3 of the Decision. `train.py` writes all rows and intervals to `artifacts/decision_results.csv`.

The 32 cases in `eval/cases.csv` are real CheckThat test posts without a face: 16 normal, 6 hard (such as mute-word traps), 6 that should be hidden and fact-checked, and 4 out of scope (Arabic and Spanish). Two examples:

| Case | Kind | Post (shortened) | Expected | Product | Mute words |
| ---- | ---- | ---------------- | -------- | ------- | ---------- |
| h02 | hard | "Peatlands can play an important role in #climatechange mitigation by providing secure long-term storage of carbon..." | show | show, P(claim) 0.09, correct | hide, since "secure" contains "cure" |
| r01 | review | "#WHO confirms mandatory face masks for the community do not work against SARSCoV2" | hide and fact-check | warn, P(claim) 0.78, counted wrong | show |

| Case | Kind | Post (shortened) | Expected | Product | Mute words |
| ---- | ---- | ---------------- | -------- | ------- | ---------- |
| h02 | hard | "Peatlands can play an important role in #climatechange mitigation by providing secure long-term storage of carbon..." | show | show, P(claim) 0.09, correct | hide, since "secure" contains "cure" |
| r01 | review | "#WHO confirms mandatory face masks for the community do not work against SARSCoV2" | hide and fact-check | warn, P(claim) 0.78, counted wrong | show |

| Kind         | Cases | Correct (product) | Correct (mute words) | Sent to review |
| ------------ | ----- | ----------------- | -------------------- | -------------- |
| normal       | 16    | 15 (93.8%)        | 8 (50.0%)            | 2              |
| hard         | 6     | 4 (66.7%)         | 0 (0.0%)             | 1              |
| review       | 6     | 2 (33.3%)         | 1 (16.7%)            | 2              |
| out_of_scope | 4     | 3 (75.0%)         | 1 (25.0%)            | 0              |
| all          | 32    | 24 (75.0%)        | 10 (31.2%)           | 5              |

The product is weakest on the review cases (2 of 6 right). The wrong cases are c08, h05, h06, r01, r02, r03, r06 and o03.

### Which error matters more

The false negative is the bigger risk. A false positive almost always becomes a warning, undone in one click, whereas a claim already read or an image already seen cannot be undone.

| Cost band, test posts                        | Posts | Seconds | Share of lost time |
| -------------------------------------------- | ----- | ------- | ------------------ |
| Claims shown bare (false negative)           | 35    | 350     | 39.0%              |
| Claims warned (true positive)                | 209   | 314     | 34.9%              |
| Other posts warned (false positive, warning) | 129   | 194     | 21.6%              |
| Other posts hidden (false positive, hide)    | 2     | 40      | 4.5%               |

Misses are the largest source of lost time although each costs half as much as a false hide. Among false positives, only the hide matters, because the user never sees it to correct it. The hide threshold therefore sits at 0.90, and the bandit may never hide more than 40% of recent posts.

### Cost and latency

| Component                                                                 | Runs on                   | Tokens per call           | Euros per call | Seconds per call                                                     | Share of posts          |
| ------------------------------------------------------------------------- | ------------------------- | ------------------------- | -------------- | -------------------------------------------------------------------- | ----------------------- |
| Vision (CLIP + 3 probes: 2 on the image, 1 on the text), fusion, decision | Local server (laptop GPU) | 0                         | 0              | 0.18 median, 0.41 at the 75th percentile, for the whole scoring path | 100%                    |
| Fact-check agent (Gemini Flash + Google Search), live                     | Gemini API                | 1,678 mean (747 to 2,802) | 0.0020 mean    | 16.3 mean (7.3 to 24.6)                                              | 2.6% live, 4.8% on test |
| Fact-check agent, on the 27 hand-written claims                           | Gemini API                | 3,872 mean (697 to 12,680) | 0.0056 mean   | 39.9 mean (9.1 to 128.1)                                             |                         |
| **Average per post** (live)                                               |                           | 44                        | 0.00005        | 0.18 on the path to the screen                                       |                         |

The live rows come from the 9 fact-checks logged on 28 and 29 November. The agent runs in the background, so its 16 seconds never delay the feed. At 300 posts a day, the live hide share gives about 8 fact-checks a day and €0.47 a month per user (€0.87 at the test share of 4.8%, €1.31 at the cost of the hand-written claims). Prices are list prices converted at 0.86 €/USD in `config.py`.

## Operations

Every request is logged as one line, and nothing in it can identify a person or a post's content.

| Field                    | Content                                                                                                         |
| ------------------------ | --------------------------------------------------------------------------------------------------------------- |
| Input summary            | Hash of the text, word count, image yes/no, video yes/no                                                        |
| Features                 | Words, share of capitals, image yes/no, P(claim \| text), P(claim \| image), P(disturbing), confidence          |
| Outputs                  | Each component's scores, the fusion's decision and reasons, the agent's verdict and sources, the final decision |
| Versions                 | Vision probes, fusion, decision rule, agent model and prompt, bandit version                                    |
| Policy                   | Arm played, its thresholds, the probability it was picked, whether the guardrail forced it, spot-check yes/no   |
| Run                      | Latency, tokens, euros, source (App tab or extension)                                                           |
| Feedback (separate file) | The user's label (slop / wanted), where it came from, the reward                                                |
| Events (separate file)   | Show clicks, fact-check verdicts as they land                                                                   |

The Monitoring tab plots, per hour, the share of posts sent to review, the share of 👎 and the mean confidence. The drift check computes the PSI of each logged feature over the last 100 requests against a reference set, with five quantile bins, from 20 requests on. It alerts when the PSI exceeds both 0.25 and 3 times what chance alone gives for the two sample sizes, (bins - 1) x (1/n reference + 1/n live), because with 40 reference and 20 live posts chance alone gives 0.30. A second alert fires when more than 40% of at least 20 rated requests are 👎.

The reference set keeps the live share of posts without images (about 57%), or the image features would alert every day.

`main.py drift-demo` ran on 16 normal inputs and 12 shifted ones (Spanish tweets without an image), with thresholds of 0.95 and 1.2. No feature alerted on the normal batch (highest PSI 0.50). On the shifted batch, the share of posts with an image (7.64), P(claim | image) (2.13) and P(disturbing) (2.25) alerted. The alert thus caught the missing images rather than the language. With one normal batch of 16, the false-alarm rate is a first check, not a stable estimate.

## Failures

| Cause                                        | Component                | Evidence                                                                                     | Change made, or fix planned                                                       |
| -------------------------------------------- | ------------------------ | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| Claims worth checking shown bare             | Fusion                   | 35 of 277 test claims (12.6%), 23% of them video thumbnails against 13% of the claims caught | More video posts in training, or a text-only route for thumbnails                 |
| Wanted posts hidden                          | Fusion                   | 2 of 459 other test posts (0.4%)                                                             | Hide threshold kept at 0.90, guardrail at 40% hidden                              |
| Disturbing real photos missed                | Vision, disturbing probe | 55% of disturbing LAION images below the 0.72 threshold (33% at 0.49)                        | Threshold chosen on a validation split, more real photos                          |
| Meme graphics flagged as disturbing          | Vision, disturbing probe | Live test, 30 November: a picture of laughing emojis read as "may show violence"             | Threshold raised from 0.49 to 0.72 (3% of safe images flagged instead of 5%)      |
| Fact-check rarely settles                    | Agent                    | 6 of 9 live checks "unverified"                                                              | The post falls back to a warning, which is safe but makes the hide almost useless |
| Strictest settings blurred nearly every post | Decision and bandit      | Live test, November 2026                                                                     | Lowest warning threshold fixed at 0.10, bandit prior tightened                    |

We would fix the disturbing probe first: its misses do the most harm, and its weakness (real photos) is what X shows most.

## Decision

The review rule has two levels. P(claim) at or above 0.90 hides the post and sends it to the agent. P(claim) between 0.18 and 0.90, or P(disturbing) at or above 0.72, gives a warning left to the user's judgement. At 300 posts a day, our feed gives about 8 fact-checks and 90 warnings per user (14 and 138 on the test set).

Our decision is **go with conditions**. The product saves 12.7 minutes a day against no filter and 1.4 against warning on everything, catches 87% of the claims worth checking and hides fewer than 1 wanted post in 100, while mute words catch 3%. The conditions:

1. The disturbing threshold is re-chosen on a split of the training images and its recall on real photos measured again. Until then, the product presents the disturbing warning as a partial safety net.
2. A "false" or "misleading" verdict keeps a post hidden only once the agent is right on a larger labelled set (20 of 27 so far). Meanwhile, the fallback to a warning keeps it safe.
3. The live share of warned posts stays under 40%, above which warnings go unread and 1.5 seconds stops being realistic.
4. The drift alert's false-alarm rate is measured on several normal batches, not one.

## Bonus: reinforcement learning

The trained thresholds fit the average annotator, while some users want more warnings and others fewer. The bandit (`bandit.py`) therefore picks each post's thresholds from five arms.

| Arm                | Warn from | Hide from | Live posts played |
| ------------------ | --------- | --------- | ----------------- |
| fewest-warnings    | 0.82      | 0.94      | 6                 |
| fewer-warnings     | 0.30      | 0.94      | 50                |
| current (train.py) | 0.18      | 0.90      | 151               |
| more-warnings      | 0.12      | 0.88      | 49                |
| most-warnings      | 0.10      | 0.78      | 25                |

When the user answers "slop" or "I wanted this", the bandit updates its posterior over that user's calibration curve, P(slop | score) = sigmoid(a + b x logit(q(score))), with q the annotators' curve on the validation posts. For each draw, it computes every arm's expected seconds lost with the same costs as above, and Thompson sampling plays the cheapest. The user then sees more or fewer warnings, and the Monitoring tab shows how likely each arm is to be picked next.

The reward is the time the decision saved under the user's label, scaled as 1 - seconds lost / 20. What it could reward by accident was the main design problem. Users open hidden posts they suspect they wanted far more often than slop, so answers after a Show click lean toward "wanted", and a bandit trained on them learns to hide less. Our first version did exactly this and lost time against the fixed band (1.320 against 1.221 seconds per post for the average simulated user). Answers are therefore treated by source:

- Spot-checks, asked on a random 3% of posts whatever the decision, are unbiased and set both the level (a) and the slope (b).
- Answers after Show and 👍/👎 in the App tab get their own intercept, so they teach the slope only (outcome-dependent sampling only shifts the intercept of a logistic model, Prentice and Pyke, 1979).
- "Mop this", which only ever says slop, is logged but not learned from. Every answer has a 3% chance of being a slip.

A spot-check rewards within seconds, but a hidden post only after a Show click, so hides get the fewest labels. A guardrail therefore forces the trained band whenever more than 40% of the last 200 posts were hidden.

Thompson sampling was chosen over ε-greedy because every label informs all arms (they are thresholds on the same score), and exploration stops once the posterior is narrow. Each arm keeps at least a 1% chance, so propensities stay positive. Exploring costs users a worse arm on some posts: the first wide prior played the trained band on only 35% of live posts and let borderline claims through, so we tightened it to 71%.

| Simulated user (3,000 test posts, about 10 days, mean of 5 runs) | Fixed band   | First bandit (biased reward) | This bandit | Best arm in hindsight   | Minutes saved per day vs fixed band, last 1,000 posts |
| ---------------------------------------------------------------- | ------------ | ---------------------------- | ----------- | ----------------------- | ----------------------------------------------------- |
| Average (annotators' own labels)                                 | 1.221 s/post | 1.320                        | 1.222       | 1.149 (more-warnings)   | 0.45                                                  |
| Wants more warnings (logit +1.5)                                 | 1.703        | 1.729                        | 1.605       | 1.457 (more-warnings)   | 0.88                                                  |
| Wants fewer warnings (logit -2.0)                                | 0.853        | 0.898                        | 0.817       | 0.624 (fewest-warnings) | 0.27                                                  |

The gains are real but small, 0.3 to 0.9 minutes a day once learnt. Only the simulation shows learning: its users scroll the CheckThat test posts, with wishes shifted on the logit scale and behaviour set by us in `SIM_USER`. In real use, the bandit chose the thresholds of all 281 posts our extension scored, but we gave only 5 answers (4 "slop", 1 "wanted"), none on a spot-check, so the live policy is still the prior.

Three risks remain. A drift toward hiding would never be corrected by labels, which is what the guardrail and spot-checks are for. Users mostly answer when they disagree, and frequent answerers weigh more. Finally, the prior comes from pre-2023 tweets, and our feed already scores lower (0.24 against 0.31), so it may be off until spot-checks accumulate.

## How to run it

1. `uv sync`, then copy `.env.example` to `.env` and set `GEMINI_API_KEY`. `HF_TOKEN` is only needed by `data/fetch_data.py` to download UnsafeBench (accept its terms on Hugging Face first).
2. Only to retrain: `uv run python data/fetch_data.py`, then `uv run python train.py`. The models in `artifacts/models/` are enough to run the app, and the first run downloads CLIP ViT-B/32 (about 600 MB).
3. `uv run python app.py` for the App and Monitoring tabs.
4. For the extension: `uv run python server.py`, then load `extension/` unpacked in Chrome (developer mode) and open x.com. If X changes its page structure, only the selectors at the top of `extension/content.js` need updating.

## AI use

We acknowledge the use of Claude (Claude Code) to write and debug most of the Python code (`pipeline.py`, `components.py`, `train.py`, `decision.py`, `bandit.py`, `factcheck.py`, `judge.py`, `monitor.py`, `app.py`, `server.py`) and the browser extension, starting from the course template and our assignments 1 to 3. We also used it to find public datasets, to check this report's numbers against `artifacts/` and the logs, to review drafts against the brief and to proofread. The slides (`presentation.html`) were generated with Claude from this report, then checked and edited by the team.

The decisions were ours: the problem and the pivot after the first live test, the two harms, the components and how they connect, the cost table, the baseline, the metrics, the drift threshold, the review rule, the bandit's reward, the 32 test cases, our labels on the agent's verdicts, and the analysis and decision. We ran everything ourselves, and each member can explain the parts they built (see `CONTRIBUTIONS.md`).