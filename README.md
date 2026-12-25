<p>
<picture>
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/dupre1/dupre1/main/assets/residuals-mobile.svg">
  <img width="100%" alt="Bastian Dupré, written in the points of a residual plot. There is still signal in what the model got wrong." src="https://raw.githubusercontent.com/dupre1/dupre1/main/assets/residuals.svg">
</picture>
</p>

### Machine learning engineer for LLM agents, RAG and evaluation

I build AI systems end to end and prove what makes them better. At SAP I built a RAG assistant that drafts answers to customer support requests, agentic workflows in LangGraph, and the evaluation behind both. My master's thesis there tells a team whether a weak model needs a better model or better data, before anyone pays for more training.

**Available full-time from May 2027.** Based in Germany, open to Zurich, Munich and Singapore.

<!-- Contact: fill in and remove the comment marks
[LinkedIn](https://www.linkedin.com/in/YOUR-NAME) · [E-mail](mailto:YOUR-ADDRESS)
-->

### Impact

- **19 % to 78 % correct answers** (p < 0.001) from an LLM agent, by grounding it in the schema of its own data and linking names to entities.
- **8x faster market research** with a fine-tuned DistilBERT pipeline. By hand, 500 companies took up to 12 working days.
- **22,611 messy mentions merged into 6,841 organisations** with 99.2 % precision and 59 % recall, so far fewer buyers show up twice.
- **Fix the model or fix the data:** independence tests on model errors that answer this before a team spends more on training.

<br>

<p>
<a href="https://github.com/dupre1/einkaufsagent-showcase">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="https://raw.githubusercontent.com/dupre1/dupre1/main/assets/ablation-dark-mobile.svg">
    <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/dupre1/dupre1/main/assets/ablation-light-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/dupre1/dupre1/main/assets/ablation-dark.svg">
    <img width="100%" alt="Share of 32 questions answered correctly: vector search only 3 %, LLM writes the query 19 %, plus schema and entity links 78 %, plus modelling guide 81 %, plus repair loop 88 %." src="https://raw.githubusercontent.com/dupre1/dupre1/main/assets/ablation-light.svg">
  </picture>
</a>
</p>

**[Einkaufsagent](https://github.com/dupre1/einkaufsagent-showcase)** lets anyone ask 1.9 million facts about EU tenders in plain language and see the evidence behind each answer. The ablation shows where the gain comes from, so effort goes into the part that pays.

`LLM agents` `RAG` `knowledge graph` `LangGraph` `hybrid search` `MCP` `LLM evaluation`

<br>

<p>
<a href="https://github.com/dupre1/smart-farming-showcase">
  <picture>
    <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/dupre1/dupre1/main/assets/field-mobile.svg">
    <img width="100%" alt="Map of farm fields in 10 metre pixels, coloured by soil moisture. See where a field needs water, with no sensors in it." src="https://raw.githubusercontent.com/dupre1/dupre1/main/assets/field.svg">
  </picture>
</a>
</p>

**[Smart Farming](https://github.com/dupre1/smart-farming-showcase)** turns open satellite and weather data into irrigation maps, so a farm needs no hardware in the ground. It covers everything from data ingestion to the web app, in nine services with more than 1,400 tests. A new model goes live only if it beats the current one on unseen regions.

`PyTorch` `transformers` `physics-informed ML` `data pipelines` `FastAPI` `React` `Docker`

<br>

### More work

- **[Industry classification](https://github.com/dupre1/Branchen_Klassifikator)** (NLP, fine-tuning): replaces manual market research in the packaging industry. Bachelor's thesis with JH-Holding.
- **[Apple quality grading](https://github.com/dupre1/AppleGrade_Classificator)** (computer vision, explainability): 87.5 % accuracy, and a SHAP analysis that caught the best model reacting to the background. Presented at TWDI Munich 2026.
- **[Scrap detection on Azure](https://github.com/dupre1/Azure_BigData_ScrewDetection)** (cloud, streaming, MLOps): designed for 1,000 parts a minute, with a cost model that shows when it would pay off.

### Skills

- **LLM systems:** agents, RAG, tool use, MCP, LangGraph, LangChain, Hugging Face
- **Evaluation:** ablations, LLM-as-a-judge, retrieval metrics, significance tests, error analysis
- **Machine learning:** Python, PyTorch, fine-tuning, NLP, computer vision, statistics
- **Production:** FastAPI, Docker, CI/CD, Azure, SQL, TypeScript

### Research

First author of a manuscript on residual diagnostics. OxML 2026, representation learning and generative AI. M.Sc. Business Informatics, expected February 2027, current grade 1.4 (German scale, 1.0 is best).

<sub>The plot at the top is a real test. Shuffle the errors and the name disappears, along with the significance. [See the script](https://github.com/dupre1/dupre1/blob/main/studio/build.py).</sub>
