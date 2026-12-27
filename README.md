# 🛡️ ClaimArena: AI agents that catch fake health claims

> _"Catch the fakes. Clear the honest."_

Four AI agents review a health insurance claim **by talking to each other**. Each one holds different papers, so nobody can solve it alone.
They question each other, change their minds and vote. **A person always makes the final decision.**

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![LLM](https://img.shields.io/badge/LLM-DeepSeek_V4.1_Flash-black.svg)
![Pattern model](https://img.shields.io/badge/pattern_model-random_forest-0b7a5c.svg)
![Tests](https://img.shields.io/badge/tests-58_passing-brightgreen.svg)
![Data](https://img.shields.io/badge/claims-all_invented-orange.svg)

### 🔗 [Open the demo](https://aishwaryareddy05.github.io/claimarena/) and try it live

<a href="https://aishwaryareddy05.github.io/claimarena/"><img src="docs/screenshot.png" width="90%" alt="Four agents on the left with their opinions, and their discussion about a claim on the right"/></a>

---

## 📌 Table of contents

[Problem](#-the-problem) · [Overview](#-high-level-overview) · [System architecture](#-system-architecture) · [Request flow](#-end-to-end-request-flow) · [Agent roles](#-agent-roles) · [Inside the discussion](#-inside-the-discussion) · [Components](#-component-architecture) · [Learning](#-how-it-learns) · [Evaluation](#-evaluation) · [Results](#-results) · [Quick start](#-quick-start) · [Decisions](#%EF%B8%8F-design-decisions) · [Roadmap](#%EF%B8%8F-roadmap)

---

## 🎯 The problem

A hospital claim is a pile of papers: a bill, medical records, lab reports, notes. A fake often looks normal in each paper and only
shows when **two papers disagree**. Honest claims have slips too, and a tool that only hunts for fraud punishes those people.
So ClaimArena gives one agent the job of defending the patient.

---

## 🧭 High-level overview

- **Input:** one health insurance claim, with its bill, medical records, lab reports and notes
- **Brain:** four AI agents and a Team Lead in one shared discussion
- **Tools:** exact checks, a past-claim search and a trained pattern model
- **Safety:** fixed rules turn votes and proof into advice. The AI can never reject a claim
- **Output:** looks fine, ask the hospital, or send to an investigator, with the reason and a drafted message

---

## 🧩 System architecture

```mermaid
flowchart TB
    claim(["Hospital claim"]):::io --> split{{"<b>Split the papers</b><br/>phone, bank and policy number hidden"}}:::code
    split -- "bill, ledger" --> bill
    split -- "medical records" --> med
    split -- "past claims" --> link
    split -- "details, notes" --> pat

    subgraph room ["The team room"]
        bill["<b>Bill Reader</b><br/>bill maths<br/>date check"]:::bill
        med["<b>Medical Reviewer</b><br/>day counter"]:::med
        link["<b>Link Finder</b><br/>claim search<br/>pattern model"]:::link
        pat["<b>Patient Defender</b><br/>name check"]:::pat
        table(["<b>Shared discussion</b><br/>everyone hears every message, question and change of mind"]):::talk
        bill <==> table
        med <==> table
        link <==> table
        pat <==> table
    end

    table ==> lead["<b>Team Lead</b><br/>Was a worry dropped<br/>without written proof?"]:::lead
    lead -. "which record explains it?" .-> table
    lead ==> rules{{"<b>Fixed safety rules</b><br/>votes and proof become advice"}}:::code
    rules --> ok(["Looks fine"]):::ok
    rules --> ask(["Ask the hospital"]):::ask
    rules --> inv(["Send to an investigator"]):::inv
    rules -. "AI failed" .-> hand(["Check by hand"]):::io
    ok --> officer(["<b>The claims officer decides</b>"]):::lead
    ask --> officer
    inv --> officer
    hand --> officer

    classDef io fill:#f3f4f7,stroke:#8b919c,color:#16181d
    classDef code fill:#ffffff,stroke:#16181d,color:#16181d
    classDef talk fill:#ffe66b,stroke:#8a6d00,color:#16181d
    classDef lead fill:#16181d,stroke:#16181d,color:#ffffff
    classDef bill fill:#1f5fbf,stroke:#174a96,color:#ffffff
    classDef med fill:#0b7a5c,stroke:#085c45,color:#ffffff
    classDef link fill:#94520a,stroke:#6f3d07,color:#ffffff
    classDef pat fill:#a83262,stroke:#7f254a,color:#ffffff
    classDef ok fill:#dff2e7,stroke:#0b5237,color:#0b5237
    classDef ask fill:#fff0b3,stroke:#8a6d00,color:#574300
    classDef inv fill:#fde0d9,stroke:#85240f,color:#85240f
    style room fill:#fafbfc,stroke:#8b919c,color:#16181d,stroke-dasharray:6 4
    linkStyle 5 stroke:#1f5fbf,stroke-width:3px
    linkStyle 6 stroke:#0b7a5c,stroke-width:3px
    linkStyle 7 stroke:#94520a,stroke-width:3px
    linkStyle 8 stroke:#a83262,stroke-width:3px
```

The language model talks. Ordinary code does the sums, dates, searches and the final advice, so those can be checked and repeated.

---

## 🔁 End-to-end request flow

```mermaid
sequenceDiagram
    autonumber
    actor U as Claims officer
    participant P as Web page
    participant S as Live server
    participant R as Team room
    participant T as Checks and pattern model
    participant A as Four agents (LLM)
    participant X as Safety rules

    U->>P: Choose a claim, or make a fake
    P->>S: Send the claim
    S->>R: Open a team room
    R->>T: Check sums, dates, names and past claims
    T-->>R: Results and any warning
    par Before hearing anyone else
        R->>A: Give each agent only its own papers
        A-->>P: Four opening messages
    end
    loop Until all agree, or nine messages
        R->>A: Your papers + everything said so far
        A-->>R: Message, opinion, two facts that clash
        R->>R: Are both facts really in the claim?
        R-->>P: Show the message live
    end
    R->>X: Votes, proof and warnings
    X-->>P: Advice, reason and a drafted message to the hospital
    P-->>U: You make the final decision
```

---

## 🤖 Agent roles

| Agent | Holds | Tools | Job |
|---|---|---|---|
| 🔵 **Bill Reader** | Bill, hospital ledger, policy dates | Bill maths, date check | Does the bill make sense? |
| 🟢 **Medical Reviewer** | Admission form, discharge summary, medicines, nursing chart, lab reports | Day counter | Does the treatment fit the illness? |
| 🟠 **Link Finder** | No papers, only past claims | Past-claim search, pattern model | Is this linked to another claim? |
| 🔴 **Patient Defender** | Patient details and all notes | Name check | Is there an honest explanation? |
| ⚫ **Team Lead** | The discussion | None | Was a worry dropped without written proof? |

---

## 💬 Inside the discussion

### Who speaks next

No order is scripted. A question goes straight to the agent who can answer it.

```mermaid
flowchart TB
    open["<b>Everyone shares what they hold</b><br/>nobody has heard the others yet"]:::a --> pick{"Was someone<br/>asked a question?"}:::q
    pick -- "yes" --> asked["That agent<br/>speaks next"]:::b
    pick -- "no" --> quiet["Whoever spoke<br/>least speaks next"]:::b
    asked --> turn["<b>Compare, answer, change your mind if needed</b><br/>code checks that any clash is two real facts in two documents"]:::a
    quiet --> turn
    turn --> done{"All agree and nothing open,<br/>or nine messages?"}:::q
    done -- "no" --> pick
    done -- "yes" --> lead["<b>Team Lead closes</b>"]:::lead

    classDef a fill:#e6effb,stroke:#1f5fbf,color:#123a75
    classDef b fill:#e1f3ec,stroke:#0b7a5c,color:#085c45
    classDef q fill:#fff0b3,stroke:#8a6d00,color:#574300
    classDef lead fill:#16181d,stroke:#16181d,color:#ffffff
```

### A real discussion

Claim CA-049, shortened. The patient was treated for a kidney stone, but the lab report points to dengue.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "15px", "actorBkg": "#16181d", "actorTextColor": "#ffffff", "actorBorder": "#16181d", "actorLineColor": "#8b919c", "signalColor": "#59606b", "signalTextColor": "#16181d", "noteBkgColor": "#ffffff", "noteTextColor": "#16181d", "noteBorderColor": "#8b919c", "sequenceNumberColor": "#ffffff", "labelBoxBkgColor": "#ffe66b", "labelTextColor": "#16181d"}}}%%
sequenceDiagram
    autonumber
    box rgb(222, 233, 249) Bill, ledger
    participant B as Bill Reader
    end
    box rgb(220, 241, 234) Medical records
    participant M as Medical Reviewer
    end
    box rgb(246, 232, 214) Past claims
    participant L as Link Finder
    end
    box rgb(247, 224, 234) Details, notes
    participant P as Patient Defender
    end

    Note over B: Stone removal,<br/>Rs 87,000
    Note over M: Kidney stone, but the<br/>platelet count<br/>supports dengue
    Note over L: No links,<br/>low risk score
    Note over P: Name matches,<br/>notes are blank

    B->>P: My bill fits a stone, not dengue. I now say investigate.
    M->>P: The dengue mark has no written explanation.
    L->>M: Is there a dengue test, or only a platelet count?
    M-->>L: Only a platelet count. No dengue test.
    P->>M: My notes are blank. I cannot explain it either.
    B->>M: My bill has no dengue test or treatment.
    L->>M: That settles my question. I now say investigate.

    Note over B,P: Four votes to investigate. The dengue mark is still unexplained.
```

---

## 🧱 Component architecture

```mermaid
flowchart TB
    subgraph screen ["🖥️ Screen"]
        page["<b>Web page</b><br/>web/page.html"]
        saved["<b>Public page</b><br/>docs/index.html"]
    end
    subgraph app ["⚙️ App"]
        server["<b>Live server</b><br/>live_app.py"]
        arena["<b>Claim maker and lessons</b><br/>live.py"]
    end
    subgraph agents ["🤖 Agent layer"]
        room["<b>Team room</b><br/>room.py"]
        proof["<b>Proof check</b><br/>evidence.py"]
        client["<b>AI connection</b><br/>llm.py"]
    end
    subgraph tools ["🔎 Tools without AI chat"]
        checks["<b>Exact checks</b><br/>detective.py, checks.py"]
        links["<b>Past-claim search</b><br/>network.py"]
        model["<b>Pattern model</b><br/>pattern.py"]
    end
    subgraph store ["🗂️ Files"]
        data[("Claims and<br/>trained model<br/>data/")]
        results[("Discussions<br/>and scores<br/>results/")]
    end
    llm(["☁️ DeepSeek V4.1 Flash<br/>on Fireworks"])

    page <--> server
    saved <--> server
    server --> arena
    arena --> room
    room --> proof
    room --> checks
    room --> links
    room --> model
    room --> client
    client <--> llm
    model --> data
    results --> evaluate["<b>Evaluation</b><br/>evaluate.py"]
    results --> saved

    classDef box fill:#ffffff,stroke:#59606b,color:#16181d
    classDef hero fill:#ffe66b,stroke:#8a6d00,color:#16181d
    classDef cloud fill:#16181d,stroke:#16181d,color:#ffffff
    class page,saved,server,arena,proof,client,checks,links,model,data,results,evaluate box
    class room hero
    class llm cloud
    style screen fill:#e6effb,stroke:#1f5fbf,color:#123a75
    style app fill:#f3f4f7,stroke:#8b919c,color:#16181d
    style agents fill:#fffbe0,stroke:#8a6d00,color:#574300
    style tools fill:#e1f3ec,stroke:#0b7a5c,color:#085c45
    style store fill:#f7e9d9,stroke:#94520a,color:#6f3d07
```

---

## 🧠 How it learns

Two things learn. The language model is ready-made and is **not** trained.

### 1. The pattern model, before use

A Fraudster program attacks, the model trains, and the next attack leans on what got through.

```mermaid
flowchart LR
    fraud["<b>Fraudster program</b><br/>six known tricks"]:::bad --> world["Made-up<br/>claims"]:::io
    world --> train["<b>Train</b> on every<br/>claim so far"]:::med
    train --> exam{"Which tricks<br/>got through?"}:::q
    exam -- "use those more, five rounds" --> fraud
    train == "risk score<br/>and reason" ==> link["<b>Link Finder</b>"]:::link

    classDef io fill:#f3f4f7,stroke:#8b919c,color:#16181d
    classDef bad fill:#fde0d9,stroke:#85240f,color:#85240f
    classDef med fill:#e1f3ec,stroke:#0b7a5c,color:#085c45
    classDef q fill:#fff0b3,stroke:#8a6d00,color:#574300
    classDef link fill:#94520a,stroke:#6f3d07,color:#ffffff
```

It is a random forest with 200 trees. It learned from 1,800 made-up claims (1,500 honest, 300 fake) and looks at nine numbers, such as
medicine days billed for each day of the stay.

| On 1,120 test claims it had not seen | Fakes caught | Honest people wrongly flagged |
|---|---|---|
| Exact checks only | 75 of 120 | 14 of 1,000 |
| Exact checks and the trained model | **110 of 120** | 25 of 1,000 |

Wrong flags went up too, so the model's score alone can only lead to a question.

### 2. Lessons, in use

A miss becomes a short lesson, but only if it helps and hurts nobody.

```mermaid
flowchart LR
    miss["An invented fake<br/>gets through"]:::bad --> lesson["The AI writes<br/>a <b>lesson</b>"]:::med
    lesson --> t1{"Stops<br/>that fake?"}:::q
    t1 -- "yes" --> t2{"Six honest<br/>claims fine?"}:::q
    t2 -- "yes" --> keep["<b>Keep it</b><br/>for all four agents"]:::ok
    t1 -- "no" --> drop["Throw it away"]:::io
    t2 -- "no" --> drop

    classDef io fill:#f3f4f7,stroke:#8b919c,color:#16181d
    classDef bad fill:#fde0d9,stroke:#85240f,color:#85240f
    classDef med fill:#e1f3ec,stroke:#0b7a5c,color:#085c45
    classDef q fill:#fff0b3,stroke:#8a6d00,color:#574300
    classDef ok fill:#0b7a5c,stroke:#085c45,color:#ffffff
```

---

## 🧪 Evaluation

A right final answer can hide a weak agent. `python evaluate.py` scores each step of 76 saved discussions with fixed checks. No AI marks
the AI.

```mermaid
flowchart LR
    s1["<b>1. Tools</b><br/>warned on<br/>23 of 40 fakes"]:::a --> s2["<b>2. First opinions</b><br/>59% right<br/>before talking"]:::a
    s2 --> s3["<b>3. Discussion</b><br/>93% right<br/>after talking"]:::good
    s3 --> s4["<b>4. Team Lead</b><br/>stepped in<br/>2 times"]:::a
    s4 --> s5["<b>5. Final advice</b><br/>38 of 40 fakes stopped<br/>1 of 34 honest questioned"]:::lead
    facts["<b>Fact check on every message</b><br/>0 of 1,006 amounts and dates made up"]:::c
    facts -.-> s2
    facts -.-> s3

    classDef a fill:#e6effb,stroke:#1f5fbf,color:#123a75
    classDef good fill:#0b7a5c,stroke:#085c45,color:#ffffff
    classDef c fill:#ffe66b,stroke:#8a6d00,color:#16181d
    classDef lead fill:#16181d,stroke:#16181d,color:#ffffff
```

### Every agent, before and after talking

| Agent | Right before talking | Right after talking | Changed for the better / worse | First to worry about a fake | Worried about an honest claim |
|---|---|---|---|---|---|
| Bill Reader | 42 of 76 | 72 of 76 | 31 / 1 | 8 | 1 of 34 |
| Medical Reviewer | 48 of 76 | 71 of 76 | 23 / 0 | 14 | 1 of 34 |
| Link Finder | 52 of 76 | 71 of 76 | 22 / 3 | 15 | 1 of 34 |
| Patient Defender | 38 of 76 | 70 of 76 | 33 / 1 | 1 | 1 of 34 |

### Accuracy, precision, recall and F1

"Positive" means the claim needs a closer look. Precision: of the claims flagged, how many needed it. Recall: of the claims that needed
it, how many were flagged.

| Measured on | Accuracy | Precision | Recall | F1 | TP / FP / FN / TN |
|---|---|---|---|---|---|
| **Team, 36 new claims** | **94.4%** | **100%** | **91.7%** | **95.7%** | 22 / 0 / 2 / 12 |
| Team, all 76 claims | 96.1% | 97.6% | 95.2% | 96.4% | 40 / 1 / 2 / 33 |
| Fixed checks and pattern model alone, all 76 | 77.6% | 100% | 59.5% | 74.6% | 25 / 0 / 17 / 34 |

| Agent, all 76 claims | F1 before talking | F1 after talking |
|---|---|---|
| Bill Reader | 32.0% | 95.1% |
| Medical Reviewer | 51.7% | 93.8% |
| Link Finder | 60.0% | 93.8% |
| Patient Defender | 17.4% | 92.5% |

Two of the 42 claims that need a closer look are honest ones with a real error on paper, so asking the hospital is right.

**Precision would be lower in real use.** Most of these test claims are fakes, while most real claims are honest. Even a small false
alarm rate would then produce many false alarms.

- **Talking spreads the worry.** Two or more agents worried about 7 of 40 fakes before talking, and 36 after. The safety rules caught 2 more.
- **The weak point is the start.** In both missed fakes, no tool warned and no agent worried. Once somebody notices, the team rarely
  loses it. So the next step is better first reading, not more talking.
- **Limits of this check.** 40 of the 76 claims were used while building. The fact check covers amounts and dates, not every word.

---

## 📊 Results

"Stopped" means the hospital is asked a question or a person investigates.

| Test of the final version | Fakes stopped | Honest people questioned without need |
|---|---|---|
| New claims, made after the code was locked | 22 of 24 | 0 of 12 |
| Practice claims, used while building | 6 of 6 | 0 of 14 |
| Exam claims, used while building | 10 of 10 | 1 of 10 |

A discussion takes about 25 seconds and 10 AI calls. At Fireworks' listed price that is about $6 for every 1,000 claims.
Earlier results are in [docs/first-version.md](docs/first-version.md).

---

## 🛠️ Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Agent teamwork | Own orchestration in `room.py`, about 400 lines |
| Language model | DeepSeek V4.1 Flash on Fireworks, through an OpenAI-style API. Any similar model can be set in `.env` |
| Pattern model | scikit-learn random forest, saved as plain JSON |
| Data checks | Pydantic |
| Screen | Plain HTML, CSS and JavaScript, with messages streamed live |
| Tests | pytest |

---

## 📁 Project structure

```
claimarena/
├── claimarena/            # The system
│   ├── room.py            # Team room: papers, turns, votes, Team Lead, final rules
│   ├── live.py            # New claims, the AI Fraudster and lessons
│   ├── pattern.py         # The trained pattern model
│   ├── learned.py         # Trains the pattern model
│   ├── arena.py, world.py # Training rounds and made-up claims
│   ├── detective.py, checks.py, network.py, defender.py   # Exact checks and links
│   ├── evidence.py        # Is a quoted fact really in the claim?
│   └── llm.py             # AI connection
├── web/page.html          # The screen
├── live_app.py            # Live server
├── evaluate.py            # Scores every agent and step
├── prove_model.py         # Opens and retrains the pattern model
├── data/                  # 50 invented claims, answer key, trained model
├── results/               # Every saved discussion and score
├── docs/                  # Hosted demo and notes on the first version
└── tests/                 # 58 tests
```

---

## 🚀 Quick start

**On Windows:** download the project and double-click `start.bat`.

**On any computer:**

```bash
git clone https://github.com/aishwaryareddy05/claimarena.git
cd claimarena
python -m venv .venv
.venv\Scripts\activate       # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
python connect_ai.py         # asks for your Fireworks key and saves it in .env
python live_app.py           # opens http://localhost:8420
```

`.env` is ignored by Git. Never share it.

| Command | What it does | Needs a key? |
|---|---|---|
| `python live_app.py` | Live claims, and "Make your own fake" | Yes |
| `python meet.py CA-035` | One discussion in the terminal | Yes |
| `python fresh_test.py out.json 12` | 24 new fakes and 12 new honest claims | Yes |
| `python evaluate.py` | Scores the saved discussions | No |
| `python prove_model.py` | Opens the pattern model, follows one tree, trains it again | No |
| `python build_demo.py` | Rebuilds the public page, `docs/index.html` | No |
| `python -m pytest` | Runs the 58 tests | No |

### Put the live team online

The key must stay on a server, never in the web page. `render.yaml` sets up a free [Render](https://render.com) server.
The GitHub page then calls that server, and shows saved discussions while it wakes up.

A public server accepts only that one website, allows 120 claims a day and 12 an hour for each visitor, hides error details, and does not
save lessons. The counts start again if the server restarts, so use a separate AI key with little credit.

---

## ⚖️ Design decisions

| Decision | Why | What it costs |
|---|---|---|
| Split the papers between agents | If one agent sees everything, talking adds nothing | More AI calls per claim |
| Code gives the final advice, not the model | It is repeatable, and cannot be talked round | Some judgement is lost |
| A clash needs two real facts from two documents | Stops vague suspicion of honest people | Misses fraud inside one document |
| A model score alone can only lead to a question | The pattern model has false alarms | Slower action on real rings |
| If the AI fails, a person reads the claim | A failure must never look like "fine" | More manual work on bad days |
| Our own small loop, not LangGraph or CrewAI | Full control over who sees what and who speaks | No saved progress if it stops midway |

---

## 🔧 What broke, and what changed

1. **Assembly line.** In the first version each agent spoke once and passed its result on. Now they hold different papers and must talk.
2. **Groupthink.** One agent spotted a lab test for the wrong illness, and the others talked it out of the worry with a guess. The Team
   Lead now asks which written record explains a dropped worry.
3. **An ignored warning.** The Link Finder could not name the matching claim, so the team ignored a correct alarm. The tool now names it.
4. **Too many questions.** One wording change made the agents ask hospitals for needless breakdowns. It was removed.

---

## ⚠️ Known limits

- All claims are invented, and no doctor or insurance expert has checked them. Real ones are messier.
- If a hospital writes the same high price on every paper, nothing disagrees and the team will not notice. That needs a price check.
- The same claim can get a different discussion each time.
- The invented tricks are clear contradictions. Skilled fraud would be subtler.

---

## 🗺️ Roadmap

- [ ] Build the same team in LangGraph, for saved progress and pauses for human approval, and compare the two
- [ ] Store claims in a graph, to find longer chains than one shared phone or bank account
- [ ] Compare prices with past claims for the same treatment
- [ ] Improve first reading, where both missed fakes were lost
- [ ] Test on real, anonymised claims with an insurance expert

---

## 🧑‍💻 Built by

**Aishwarya Bojja**, AI engineer in Hyderabad · [Portfolio](https://aishwaryabojja.in) · [LinkedIn](https://linkedin.com/in/aishwaryabojja) · [GitHub](https://github.com/aishwaryareddy05)

**AI usage:** the code, the claims and this README were written with AI help (Claude). The choice of problem, the rejected designs and the
move to a team that really talks were mine.
