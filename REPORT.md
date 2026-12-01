# Slop Mop: a warning before claims worth checking and disturbing images on X

- **Team** (Blackboard group name):
- **Section**: [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **Space URL**: https://huggingface.co/spaces/ahub/slop_mop
- **Final commit** (tag `final`):

Every number comes from `artifacts/` or the request logs in `logs/`. Unless stated otherwise, "test" means the official CheckThat! 2023 test set (736 posts, 277 worth checking).

## Business case

Our first prototype hid clickbait and AI-generated images, and when we switched it on in our own X feed on 28 November 2026, it hid 14 of 15 posts, mostly video thumbnails that it took for AI images. What we want to avoid on X is a post that makes a factual claim we might believe before anyone has checked it, and an image that is violent, shows self-harm or is shocking. X does have tools for both, but Community Notes arrive after a post has already spread, and sensitive-media labels only appear when the uploader sets them.

The user is anyone who follows news on X, and we assume an active user scrolls past about 300 posts a day. For each post, before it reaches the screen, the product makes one of three decisions:

- **show** the post as it is.
- **warn**: blur it with the reason ("it makes a factual claim worth checking", "the image may be disturbing"), and the user opens it in one click.
- **hide**: collapse it behind the warning and send it to a fact-check agent, whose verdict decides whether it stays hidden.

The baseline is what a user can do today without us: X's mute words. We gave it twelve phrases that a careful user would plausibly mute ("breaking", "shocking", "graphic", "leaked", "hoax", "wake up", and so on, listed in `config.py`). We also report "no filter at all", since mute words turn out to be worse than nothing.

We measure success in the user's time only. Each decision is priced in seconds of attention lost, and the product is judged on the minutes it saves per day compared with the baseline. We deliberately put no money value on that time: an hourly rate would be one more assumption stacked on the time estimates, and it would not change a single threshold. The missed rate and the false-hide rate are reported next to the minutes, since a user may care about one of them more than the total.

| Outcome                                                              | Seconds lost | Reason                                                             |
| -------------------------------------------------------------------- | ------------ | ------------------------------------------------------------------ |
| Claim worth checking or disturbing image shown bare (false negative) | 10           | Read, and possibly believed or seen, before any warning            |
| Wanted post hidden (false positive on a hide)                        | 20           | The user rarely notices it, and each one costs trust in the filter |
| Any post blurred with a warning                                      | 1.5          | The user decides in one glance, whichever way                      |
| Correct show, correct hide                                           | 0            |                                                                    |

With these costs, the product saves **12.7 minutes a day** compared with no filter (95% bootstrap interval 11.1 to 14.4, on the 736 test posts) and 13.7 minutes compared with mute words. The strongest simple rival is to warn on every post, which removes every miss for 1.5 seconds a post and already saves 11.3 minutes. The product saves 1.4 minutes a day more than that (95% bootstrap interval 0.5 to 2.2) while warning on 46% of posts instead of all of them. Over a month this is about 6.4 hours that the user does not spend reading unchecked claims or looking at disturbing images without warning. In terms of exposure, 13 of every 100 posts worth checking still reach the user without a warning, against 97 with mute words. The seconds in the table are our own estimates, not measured with users, and changing them in `config.py` re-chooses every threshold when `train.py` is rerun.

## Architecture

```
x.com ──► browser extension (finds each post as X inserts it, keeps it pending, sends text + image URLs)
              │
              ▼
        server.py (local) ──► bandit picks this post's thresholds (t_low, t_high)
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

Each probability in the diagram answers the annotators' question from one part of the post only. P(claim | text) is the probability that a post contains a claim worth fact-checking, judged from its words alone, and P(claim | image) is the same probability judged from its image alone. In a second step, the fusion combines both with the other features into P(claim worth checking), the score that decides the action. For instance, on three CheckThat test posts without a face:

| Post (CheckThat test set)                                                                                      | Annotators         | P(claim \| text) | P(claim \| image) | P(claim worth checking) | Decision |
| -------------------------------------------------------------------------------------------------------------- | ------------------ | ---------------- | ----------------- | ----------------------- | -------- |
| "Google temporarily shutting down all China offices amid #coronavirus outbreak"                                | Worth checking     | 0.98             | 0.88              | 0.95                    | hide     |
| "Russia shuts its Far Eastern border at the order of PM Mishustin; the measure is aimed at taming coronavirus" | Worth checking     | 0.81             | 0.76              | 0.87                    | warn     |
| "I am always amazed how difficult it is to bypass Macro Security 🤣🤣🤣 #infosec #pentest"                     | Not worth checking | 0.01             | 0.05              | 0.04                    | show     |

The first post reports a precise event that anyone could verify, so the text probe alone is almost certain. The last one is a joke about the writer's own work. Both probes give it close to zero.

In one request, the extension keeps a new post pending (at most 8 seconds) and sends its text and image addresses to the scoring server. The server downloads the images from X's CDN only, re-encodes them as JPEG at quality 85 (as X serves them) and asks the bandit for this post's thresholds. CLIP embeds the image and the text once, and each probe returns a probability. These probabilities and seven counts from the text are the columns of the fusion model, which never sees pixels. Its output is cut into show, warn or hide, and the two features that pushed the log-odds up the most become the reasons on the warning. A hidden post goes to the agent in the background (prompt `factcheck-v5`), which must search Google first and is downgraded to "unverified" when it cites no source it could open.

We chose CLIP because one frozen encoder covers both images and text and is small enough for a free CPU Space, so the only trained parts are small logistic regressions that we can calibrate and read. A fine-tuned text model would probably gain a few points of F1 (the best team of the 2023 lab fine-tuned BERT), but it would need a GPU and would make the reasons harder to explain. Logistic regression was kept for the fusion because the thresholds are derived from the costs above, which only works if 0.8 really means 80%, and because its coefficients give the reasons directly.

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

These 11 columns are features and not labels. CheckThat gives a single label per post, the annotators' yes or no on "worth fact-checking", and that label is what the fusion learns to predict. For each of the 3,911 posts, we compute the 11 features ourselves. The two claim probabilities come from the probes trained on CheckThat (out-of-fold on the fitting posts, so the fusion sees scores the probes did not memorise), P(disturbing image) comes from the probe trained on UnsafeBench, and the other eight are read directly from the post: whether the image is a video thumbnail, plus the seven counts from the text. A post without an image goes to a second fusion with only the 8 text features, P(claim | text) and the seven counts.

The chain uses the vision module (CLIP probes) and the tabular module (fusion and cost-based decision), and the agentic LLM module as a third step on hidden posts.

## Data

| Dataset                                                                                                                                           | Used for                                       | Content                                                                                                                                            | Size used                                | Split                                                        | Licence                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ------------------------------------------------------------ | ---------------------------------------- |
| [CLEF-2023 CheckThat! Task 1A, English multimodal](https://gitlab.com/checkthat_lab/clef2023-checkthat-lab/-/tree/main/task1) (Alam et al., 2023) | Claim probes, fusion, thresholds, bandit prior | Tweets with their text and one image, labelled by annotators: does it contain a claim worth fact-checking?                                         | 3,911 tweets, 1,358 worth checking (35%) | Fit 2,627 (train + dev), validation 548 (dev_test), test 736 | None stated, research release of the lab |
| [UnsafeBench](https://huggingface.co/datasets/yiting/UnsafeBench) (Qu et al., CCS 2025), gated                                                    | Disturbing-image probe                         | LAION-5B web images and Lexica AI-generated images, labelled safe or unsafe in 11 categories. Positive = unsafe in Violence, Self-harm or Shocking | 4,285 images, 1,185 disturbing           | Train 3,463, test 822 (the dataset's own split)              | None stated, gated, "research/education" |
| Our own X feed (extension logs)                                                                                                                   | Monitoring, divergence check                   | Hashes and scores only, no text and no labels                                                                                                      | 281 posts, 28 and 29 November 2026       | None                                                         | Own data                                 |

Neither public dataset matches what the product sees on X. The table compares the CheckThat test set with the 281 posts our extension scored on our own feeds. These live posts were scored by the fusion before we removed an AI-image feature that weighed 0.05, so their P(claim) may differ from the current model's by a few hundredths.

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

To put numbers on these differences, we ran the monitor's own drift statistic (PSI, see Operations) between the two sets. The share of posts with an image has a PSI of 5.4, and P(claim | image) over all posts 0.95, both far above the 0.25 alert level. Restricted to posts that do have an image, however, P(claim | image) falls to 0.04 and P(disturbing) to 0.04. The shift is therefore in the mix of posts (fewer images, many more videos) rather than in what the images look like. Text drifts less: 0.25 for P(claim | text) and 0.38 for post length.

UnsafeBench diverges from X in a different way. In our test split, 43% of the images come from Lexica, a gallery of AI images whose prompts were written to be unsafe, and the rest are LAION web images. X mostly shows news photos, screenshots and video frames, which are closer to LAION. This matters because, at the 0.72 threshold the product uses, the probe catches 76% of the disturbing Lexica images but only 45% of the disturbing LAION ones. We only kept three categories, so nudity, hate symbols and the other UnsafeBench categories are not covered (the sexual images were never downloaded or decoded).

No personal data is stored. In CheckThat, handles become "@user", links are removed and tweet IDs are hashed before anything is written to disk. OpenCV's face detector finds a face in 31% of CheckThat images and 24% of UnsafeBench images. Dropping them would have removed a third of the news posts, so they are kept for training only and flagged (`has_face`), while test and demo examples are drawn from `has_face == 0` as the course rule requires. On the 500 test posts without a face the claim model scores an AUC of 0.869, against 0.880 on the full set. The logs never contain the text, the image, a handle or a URL, and raw data stays in the git-ignored `data/raw/`.

## Evaluation

### Components

The claim models were scored on the 736 CheckThat test posts, used once at the end. The regularisation strength and the thresholds were chosen on the 548 validation posts.

| Model                                               | AUC       | Average precision | Log loss  | F1 at 0.5 | F1, threshold tuned on validation |
| --------------------------------------------------- | --------- | ----------------- | --------- | --------- | --------------------------------- |
| Mute words (baseline)                               | 0.503     | 0.378             | 5.256     | 0.060     | 0.547 \*                          |
| Text probe only                                     | 0.861     | 0.805             | 0.469     | 0.632     | 0.719                             |
| Image probe only                                    | 0.767     | 0.670             | 0.572     | 0.528     | 0.580                             |
| Fusion, text features only (posts without an image) | 0.860     | 0.810             | 0.467     | 0.620     | 0.726                             |
| **Fusion, text + image (the product)**              | **0.880** | **0.821**         | **0.442** | **0.646** | **0.740**                         |

\* Mute words are a yes/no rule. The tuned threshold flags every post, which gives this F1 with no information at all.

The image adds 0.02 of AUC and lowers the log loss from 0.467 to 0.442, which is modest but consistent with its coefficient. As the band uses probabilities and not a single cut-off, we care more about AUC and log loss than about F1 at 0.5. For comparison, the best team of the 2023 lab reached an F1 of about 0.73 with a fine-tuned model, close to our 0.719 to 0.740 with a frozen encoder.

The fusion and the disturbing-image probe are summarised below as binary classifiers, each at the threshold the product actually uses.

| Component                   | Test data        | n (positives) | Threshold | TP  | FP  | FN  | TN  | Precision | Recall | Specificity | F1    | AUC   |
| --------------------------- | ---------------- | ------------- | --------- | --- | --- | --- | --- | --------- | ------ | ----------- | ----- | ----- |
| Claim fusion (text + image) | CheckThat test   | 736 (277)     | 0.50      | 148 | 33  | 129 | 426 | 0.818     | 0.534  | 0.928       | 0.646 | 0.880 |
| Disturbing-image probe      | UnsafeBench test | 822 (222)     | 0.72      | 146 | 16  | 76  | 584 | 0.901     | 0.658  | 0.973       | 0.760 | 0.959 |

The disturbing probe needs a closer look, since its errors are the ones that cannot be undone.

| UnsafeBench test subset    | Disturbing images | Recall | Safe images | Safe images flagged |
| -------------------------- | ----------------- | ------ | ----------- | ------------------- |
| LAION-5B (real web images) | 75                | 45.3%  | 394         | 2.0%                |
| Lexica (AI-generated)      | 147               | 76.2%  | 206         | 3.9%                |
| Category: Shocking         | 114               | 79.8%  |             |                     |
| Category: Violence         | 79                | 54.4%  |             |                     |
| Category: Self-harm        | 29                | 41.4%  |             |                     |

The threshold started at 0.49, where 5% of safe test images are flagged and 79% of disturbing ones are caught. On our own feed it blurred meme graphics (a picture of laughing emojis was read as violence), so we raised it to 0.72, where 3% of safe images are flagged and 66% of disturbing ones are caught. Two limits apply. The threshold was set on the test images themselves, so the recall is slightly optimistic and should be re-measured with a threshold chosen on a split of the training images. The second limit weighs more for this product: on real photos, which is what X mostly shows, fewer than half of the disturbing images (45%) are now caught.

The fact-check agent was run on the hand-written cases and returned 27 verdicts: 15 supported, 7 misleading, 2 no claim, 2 unverified and 1 false. We labelled each verdict as correct or wrong: 20 were correct and 7 wrong. The LLM judge agreed with our labels on 15 of the 27 verdicts (56%), with a Cohen's kappa of -0.18, which is no better than chance. It marked 22 verdicts as correct, including all 7 that we had labelled wrong, so it is too lenient to replace our own labels. On these hand-written claims a check cost on average 3,872 tokens, €0.0056 and 39.9 seconds, two to three times as much as in live use (see Cost and latency). In live use on our X feed, on 28 and 29 November, the agent ran on 9 hidden posts and returned "unverified" 6 times, "supported" twice and "misleading" once.

### End to end

The chain without the agent was run on the 736 test posts, since the CheckThat label says whether a claim is worth checking and not whether it is true. Each design is shown as a confusion matrix, then with the same key metrics, where a post counts as flagged when it is warned or hidden.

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

Mute words lose more time than no filter because they hide 12 wanted posts for every 9 claims they catch. The single threshold catches about half of the claims but hides 7% of the other posts. The band moves most of the uncertain posts into a warning, which is why its precision is lower and its false-hide rate falls from 7.2% to 0.4%. Warning on every post is the hardest design to beat on time alone, because a warning costs only 1.5 seconds and removes every miss. The product beats it by 1.4 minutes a day (95% bootstrap interval 0.5 to 2.2), a small margin that only exists because the band shows 49% of posts without a warning. Warning on everything would also break condition 3 of the Decision, since users who see a warning on every post stop reading them. All rows of this table and both intervals are written by `train.py` to `artifacts/decision_results.csv`.

Hand-written cases (`eval/cases.csv`, 32 cases). The product was run on every case and compared with the mute-words baseline.

| Kind         | Cases | Correct (product) | Correct (mute words) | Sent to review |
| ------------ | ----- | ----------------- | -------------------- | -------------- |
| normal       | 16    | 15 (93.8%)        | 8 (50.0%)            | 2              |
| hard         | 6     | 4 (66.7%)         | 0 (0.0%)             | 1              |
| review       | 6     | 2 (33.3%)         | 1 (16.7%)            | 2              |
| out_of_scope | 4     | 3 (75.0%)         | 1 (25.0%)            | 0              |
| all          | 32    | 24 (75.0%)        | 10 (31.2%)           | 5              |

The product handles 75% of the cases correctly against 31% for mute words. It is weakest on the review cases, where it gets 2 of 6 right and sends only 2 to a person. The wrong cases are c08, h05, h06, r01, r02, r03, r06 and o03.

### Which error matters more

For this product, the false negative is the bigger risk: a claim worth checking, or a disturbing image, shown without any warning. A false positive almost always becomes a warning, which costs the user a glance and can be undone in one click. A false negative cannot be undone, since by the time the user knows the post was worth a warning, they have already read the claim or seen the image. For disturbing images, the 10 seconds in our cost table even understate the harm, as the damage is not lost time. The way the lost minutes split up in the product's matrix supports this.

| Cost band, test posts                        | Posts | Seconds | Share of lost time |
| -------------------------------------------- | ----- | ------- | ------------------ |
| Claims shown bare (false negative)           | 35    | 350     | 39.0%              |
| Claims warned (true positive)                | 209   | 314     | 34.9%              |
| Other posts warned (false positive, warning) | 129   | 194     | 21.6%              |
| Other posts hidden (false positive, hide)    | 2     | 40      | 4.5%               |

False negatives are the largest single source of lost time even though a missed post costs half as much as a false hide. The false positive that does matter is the hide, because it is invisible: a user cannot correct a post they never knew was there, and each one makes them trust the filter less. That is why the hide threshold sits at 0.90 and why the bandit may never hide more than 40% of recent posts. Given these two risks, the design accepts many cheap false positives (129 wanted posts warned) to keep false negatives at 13% and false hides under 1%.

### Cost and latency

| Component                                                                 | Runs on                   | Tokens per call           | Euros per call | Seconds per call                                                     | Share of posts          |
| ------------------------------------------------------------------------- | ------------------------- | ------------------------- | -------------- | -------------------------------------------------------------------- | ----------------------- |
| Vision (CLIP + 3 probes: 2 on the image, 1 on the text), fusion, decision | Local server (laptop GPU) | 0                         | 0              | 0.18 median, 0.41 at the 75th percentile, for the whole scoring path | 100%                    |
| Fact-check agent (Gemini Flash + Google Search), live                     | Gemini API                | 1,678 mean (747 to 2,802) | 0.0020 mean    | 16.3 mean (7.3 to 24.6)                                              | 2.6% live, 4.8% on test |
| Fact-check agent, on the 27 hand-written claims                           | Gemini API                | 3,872 mean (697 to 12,680) | 0.0056 mean   | 39.9 mean (9.1 to 128.1)                                             |                         |
| **Average per post** (live)                                               |                           | 44                        | 0.00005        | 0.18 on the path to the screen                                       |                         |

The live rows come from the 9 fact-checks in the event logs of 28 and 29 November, and the share of posts is the hide share at the trained band on our feed. The agent runs in the background, so its 16 seconds never delay the feed: the post is already hidden, and the extension asks for the verdict again until it arrives. At 300 posts a day (9,000 a month), the live hide share means about 8 fact-checks a day, 234 a month and €0.47 a month per user, or €0.87 at the test-set share of 4.8%. The hand-written claims cost almost three times as much per check, and at that cost the month would come to €1.31. The Gemini prices are list prices converted at 0.86 €/USD in `config.py` and should be checked against the current price list. Grounded search is free up to the free tier's daily limit.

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

The Monitoring tab plots, per hour, the share of posts sent to review, the share of 👎 among rated requests and the mean confidence. The drift check computes the PSI of each logged feature over the last 100 requests against a reference set, with five quantile bins, and stays silent below 20 requests. It alerts when the PSI exceeds both 0.25, the usual level for a large shift, and 3 times what chance alone gives for the two sample sizes, (bins - 1) x (1/n reference + 1/n live). We added the second condition because, with 40 reference posts and 20 live ones, chance alone already gives 0.30. A second alert fires when more than 40% of at least 20 rated requests are 👎.

The comparison in the Data section is the main lesson for the reference set. If the reference is drawn from CheckThat posts, which all have an image, the image features will alert on every normal day of our feed. The reference set must therefore keep the live share of posts without images (about 57%) and of videos.

We ran `uv run python main.py drift-demo` on 16 normal inputs and 12 inputs shifted on purpose. The alert fires when a feature's PSI exceeds 0.25 and also 3 times the PSI expected by chance for the two sample sizes, which gave thresholds of 0.95 for the normal batch and 1.2 for the shifted one. On the normal inputs no feature alerted, and the highest PSI was 0.50, for confidence. On the shifted inputs three features alerted: the share of posts with an image (PSI 7.64), P(claim | image) (2.13) and P(disturbing) (2.25). The alert therefore stays quiet on normal inputs and fires on shifted ones. The false-alarm rate was measured on a single batch of 16 normal inputs, so it is a first check and not a stable estimate.

## Failures

| Cause                                        | Component                | Evidence                                                                                     | Change made, or fix planned                                                       |
| -------------------------------------------- | ------------------------ | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| Claims worth checking shown bare             | Fusion                   | 35 of 277 test claims (12.6%), 23% of them video thumbnails against 13% of the claims caught | More video posts in training, or a text-only route for thumbnails                 |
| Wanted posts hidden                          | Fusion                   | 2 of 459 other test posts (0.4%)                                                             | Hide threshold kept at 0.90, guardrail at 40% hidden                              |
| Disturbing real photos missed                | Vision, disturbing probe | 55% of disturbing LAION images below the 0.72 threshold (33% at 0.49)                        | Threshold chosen on a validation split, more real photos                          |
| Meme graphics flagged as disturbing          | Vision, disturbing probe | Live test, 30 November: a picture of laughing emojis read as "may show violence"             | Threshold raised from 0.49 to 0.72 (3% of safe images flagged instead of 5%)      |
| Fact-check rarely settles                    | Agent                    | 6 of 9 live checks "unverified"                                                              | The post falls back to a warning, which is safe but makes the hide almost useless |
| Strictest settings blurred nearly every post | Decision and bandit      | Live test, November 2026                                                                     | Lowest warning threshold fixed at 0.10, bandit prior tightened                    |

We would fix the disturbing probe first. It is the component where a false negative does the most harm, and its weakness (real photos) is exactly what X shows most.

## Decision

The review rule has two levels. A post with P(claim) at or above 0.90 is hidden and sent to the fact-check agent. A post between 0.18 and 0.90, or with P(disturbing) at or above 0.72, gets a warning and goes to the user's own judgement. At 300 posts a day and with the trained band, the shares measured on our feed give about 8 fact-checks and 90 warnings a day per user (14 and 138 on the test set).

Our decision is **go with conditions**. On real tweets the product saves 12.7 minutes a day against no filter and 1.4 against warning on every post, catches 87% of the claims worth checking and hides fewer than 1 wanted post in 100, while mute words catch 3% and hide more wanted posts than claims. The conditions are the following:

1. The disturbing threshold is re-chosen on a split of the training images, and its recall on real photos is measured again. Until then, a disturbing warning is a partial safety net, and the product should say so.
2. A "false" or "misleading" verdict keeps a post hidden only once the agent is right on a larger set of labelled claims. So far 20 of its 27 verdicts on our hand-written claims are correct (74%), and the LLM judge cannot replace our labels (kappa -0.18). In the meantime, the fallback to a warning keeps it safe.
3. The live share of warned posts stays under 40%. Above that, users start to click through warnings without reading them, and the 1.5 seconds per warning stops being realistic.
4. The drift alert's false-alarm rate is measured on several batches of normal inputs. The drift demo used a single batch of 16, which shows the alert can stay quiet but not how often it fires by mistake.

## Bonus: reinforcement learning

The thresholds chosen in `train.py` fit the average CheckThat annotator, while some users want a warning on every unverified claim and others only on the most blatant ones. The bandit (`bandit.py`) therefore picks each post's thresholds from five arms.

| Arm                | Warn from | Hide from | Live posts played |
| ------------------ | --------- | --------- | ----------------- |
| fewest-warnings    | 0.82      | 0.94      | 6                 |
| fewer-warnings     | 0.30      | 0.94      | 50                |
| current (train.py) | 0.18      | 0.90      | 151               |
| more-warnings      | 0.12      | 0.88      | 49                |
| most-warnings      | 0.10      | 0.78      | 25                |

The loop closes as follows. The user answers "slop" or "I wanted this" on a post, and the bandit updates its posterior over that user's own calibration curve, P(user calls it slop | score) = sigmoid(a + b x logit(q(score))), where q is the annotators' curve on the validation posts. From each draw of the curve it computes every arm's expected seconds lost per post, with the same costs as above, and Thompson sampling plays the arm that is cheapest under the draw. The user then sees more or fewer warnings, and the Monitoring tab plots the share of each arm over time.

The reward is the time the decision saved under the user's own label, scaled to [0, 1] as 1 - seconds lost / 20. What it could reward by accident was the main design problem. We expect users to open hidden posts they suspect they wanted far more often than those they suspect are slop, so answers given after a Show click lean toward "wanted", and a bandit trained on them learns to hide less. Our first version did exactly this and lost more time than the fixed band for every simulated user (1.320 seconds per post against 1.221 for the average user). The current version therefore treats answers by source:

- Spot-checks, asked on a random 3% of posts whatever the decision, are unbiased and set both the level (a) and the slope (b) of the curve.
- Answers after Show and 👍/👎 in the App tab get their own intercept, so they teach the slope only (outcome-dependent sampling only shifts the intercept of a logistic model, Prentice and Pyke, 1979).
- "Mop this", which only ever says slop, is logged but not learned from, and every answer has a 3% chance of being a slip.

The reward takes seconds to arrive for a spot-check, but only arrives after a Show click for warned or hidden posts, and hidden posts are rarely opened. Hides therefore receive the fewest labels, which is why a guardrail forces the trained band whenever more than 40% of the last 200 posts were hidden.

Thompson sampling was chosen over ε-greedy because every label informs all arms at once (they are thresholds on the same logged score), and exploration then stops by itself once the posterior is narrow. Each arm keeps at least a 1% chance so that propensities stay positive for offline evaluation. Exploring costs users a worse arm on some posts. In a live test the first, wide prior played the trained band on only 35% of posts and let borderline claims through, so we tightened it until it played that band 71% of the time with no answers yet.

| Simulated user (3,000 test posts, about 10 days, mean of 5 runs) | Fixed band   | First bandit (biased reward) | This bandit | Best arm in hindsight   | Minutes saved per day vs fixed band, last 1,000 posts |
| ---------------------------------------------------------------- | ------------ | ---------------------------- | ----------- | ----------------------- | ----------------------------------------------------- |
| Average (annotators' own labels)                                 | 1.221 s/post | 1.320                        | 1.222       | 1.149 (more-warnings)   | 0.45                                                  |
| Wants more warnings (logit +1.5)                                 | 1.703        | 1.729                        | 1.605       | 1.457 (more-warnings)   | 0.88                                                  |
| Wants fewer warnings (logit -2.0)                                | 0.853        | 0.898                        | 0.817       | 0.624 (fewest-warnings) | 0.27                                                  |

The gains are real but small, between 0.3 and 0.9 minutes a day once the bandit has learnt, and the tolerant user is still far from the best arm after 3,000 posts. Only the simulation shows learning. Its users scroll the CheckThat test posts, their wishes are the annotators' curve shifted on the logit scale, and their behaviour (how often they open, answer or misclick) is set by us in `SIM_USER`. The real part is smaller: the bandit chose the thresholds of all 281 posts our extension scored on X, and we gave 5 answers (4 "slop", 1 "wanted"), none of them on a spot-check. That is far too few to move the posterior, so the live policy is still essentially the prior.

The risks are the ones the design tries to contain. Feedback loops are the first: hidden posts are rarely opened, so a drift toward hiding would never be corrected by labels. The 40% guardrail and the spot-checks are there for that reason. Who gives feedback is the second, since users answer when they disagree, and an engaged user who answers often weighs more than a passive one. Calibration is the third, because the prior is the annotators' curve on the lab's tweets, collected before 2023, and our feed already scores lower on average (0.24 against 0.31), so the starting point may be off for every user until spot-checks accumulate.

## How to run it

1. `uv sync`, then copy `.env.example` to `.env` and set `GEMINI_API_KEY`. `HF_TOKEN` is optional, but `data/fetch_data.py` needs it to download UnsafeBench, after accepting the dataset's terms on Hugging Face with the same account.
2. Only to retrain: `uv run python data/fetch_data.py` once, then `uv run python train.py` (embeddings are cached in `artifacts/cache/`). The models in `artifacts/models/` are enough to run the app. Either way, the first run downloads CLIP ViT-B/32 (about 600 MB).
3. `uv run python app.py` for the App and Monitoring tabs.
4. For the extension: `uv run python server.py`, then load `extension/` as an unpacked extension in Chrome (developer mode) and open x.com. When X changes its page structure, the selectors at the top of `extension/content.js` are the only part to update.
