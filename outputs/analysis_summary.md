# Evaluation Analysis Summary

## 1. Overall Ragas Scores (Primary Judge, In-Domain)

| Metric                               |   n |   Mean |   Median |   Std |   NaN_count |
|:-------------------------------------|----:|-------:|---------:|------:|------------:|
| faithfulness                         |  48 |  0.745 |    0.945 | 0.349 |           0 |
| answer_relevancy                     |  48 |  0.878 |    0.972 | 0.272 |           0 |
| llm_context_precision_with_reference |  48 |  0.707 |    0.917 | 0.357 |           0 |
| context_recall                       |  48 |  0.786 |    1     | 0.348 |           0 |
| factual_correctness(mode=f1)         |  48 |  0.384 |    0.43  | 0.306 |           0 |

## 2. Ragas Scores by Question Type

| question_type        |   n |   faithfulness |   answer_relevancy |   llm_context_precision_with_reference |   context_recall |   factual_correctness(mode=f1) |
|:---------------------|----:|---------------:|-------------------:|---------------------------------------:|-----------------:|-------------------------------:|
| conceptual_synthesis |  14 |          0.803 |              0.954 |                                  0.795 |            0.905 |                          0.373 |
| factual_single_hop   |  14 |          0.739 |              0.958 |                                  0.777 |            0.893 |                          0.337 |
| methodology_detail   |  14 |          0.844 |              0.822 |                                  0.58  |            0.714 |                          0.451 |
| multi_hop_synthesis  |   6 |          0.389 |              0.649 |                                  0.64  |            0.431 |                          0.367 |
| unanswerable_ood     |   5 |          0.067 |              0.2   |                                nan     |          nan     |                        nan     |

## 3. Endpoint Latency on Test Set

- `/v1/context`: n=53 | median=814 ms | IQR=82 ms (768-850) | p95=931 ms | max=1957 ms
- `/v1/chat/completions`: n=53 | median=1549 ms | IQR=531 ms (1283-1815) | p95=2891 ms | max=3218 ms

## 4. Concrete Failure Examples (Lowest-Scoring Cases)

### Q020 (methodology_detail) -- faithfulness=0.60, answer_relevancy=0.00, llm_context_precision_with_reference=0.00, context_recall=0.00, factual_correctness(mode=f1)=0.25
- **Source:** 036 - Plan-and-Act Improving Planning of Agents for Long-Horizon Tasks.pdf
- **Question:** According to the evaluation results in the paper, what were the specific success rates achieved by PLAN-AND-ACT on the WebArena-Lite and WebVoyager benchmarks?
- **Reference:** PLAN-AND-ACT achieved a 57.58% success rate on the WebArena-Lite benchmark and a text-only state-of-the-art success rate of 81.36% on WebVoyager.
- **RAG Answer:** The paper does not provide specific success rates for PLAN-AND-ACT on the WebArena-Lite and WebVoyager benchmarks. However, it does mention that PLAN-AND-ACT performs better or on-par with other prior work on the WebArena benchmark and outperforms all open-source prior work and sets a new text-only SOTA on WebVoyager.
- **Retrieved Contexts (preview):** ['WebArena Results   Method Base Model Acc. (%)   NNetNav [28] Llama-3.1-8b 16.3 AutoWebGLM [23] ChatGLM3-6B 18.2 WebPilot [60] GPT-4o 37.2 AgentOccam [54] GPT-4-Turbo 43.1 AgentOccam-Judge [54] GPT-4-Turbo 45.7 PLAN-AND-ACT Llama-70B 45.7 PLAN-AND-ACT QWQ-32B 48.15   Table 3. Comparison of methods on the WebArena benchmark. As you can see, PLAN-AN

### Q005 (methodology_detail) -- faithfulness=0.50, answer_relevancy=0.00, llm_context_precision_with_reference=0.00, context_recall=0.00, factual_correctness(mode=f1)=0.50
- **Source:** 029 - Sufficient Context.pdf
- **Question:** In the 'Sufficient Context' study, what was the reported accuracy of the LLM-based autorater used to classify instances as sufficient or not, and by what percentage did the proposed selective generation method improve the fraction of correct answers for Gemini, GPT, and Gemma?
- **Reference:** The sufficient context autorater achieved 93% accuracy, and the new selective generation method improved the fraction of correct answers among total model responses by 2–10% for Gemini, GPT, and Gemma.
- **RAG Answer:** The context does not provide specific accuracy percentages for the LLM-based autorater used to classify instances as sufficient or not. However, it does mention that the proposed selective generation method improved the fraction of correct answers for Gemini, GPT, and Gemma by 2–10% on queries that the model answers.
- **Retrieved Contexts (preview):** ['Context   0 20 40 60 80 100 Coverage (%)   60   70   80   90   100 GPT 4o - Musique P(Correct) P(Correct) + Suff. Context   0 20 40 60 80 100 Coverage (%)   0   20   40   60   80   100 Gemma 27B - Musique P(True) P(True) + Suff. Context   Figure 4: Selective Generation: Coverage vs. Selective Accuracy. For selective generation, we use a linear co

### Q044 (multi_hop_synthesis) -- faithfulness=0.00, answer_relevancy=0.00, llm_context_precision_with_reference=1.00, context_recall=0.25, factual_correctness(mode=f1)=0.00
- **Source:** 071 - LLM Agents can Autonomously Hack Websites.pdf + 009 - A qualitative shift in AI capabilities.pdf
- **Question:** How do the capabilities of LLM agents described in 'LLM Agents can Autonomously Hack Websites' exemplify the 'qualitative shift' in AI discussed in 'A qualitative shift in AI capabilities'?
- **Reference:** The capabilities of LLM agents in the first paper exemplify the 'qualitative shift' described in the second paper by demonstrating a transition from limited, specialized tools to autonomous, general-purpose agents. Specifically, 'LLM Agents can Autonomously Hack Websites' shows that frontier models 
- **RAG Answer:** I don't know.
- **Retrieved Contexts (preview):** ['Schematic of using autonomous LLM agents to hack websites.   2022; Handa et al., 2019). Despite this speculation, little is known about the capabilities of LLM agents in cybersecurity. For example, recent work has shown that LLMs can be prompted to generate simple malware (Pa Pa et al., 2023), but has not explored autonomous agents.   In this wor

### Q012 (conceptual_synthesis) -- faithfulness=0.00, answer_relevancy=0.79, llm_context_precision_with_reference=0.00, context_recall=0.50, factual_correctness(mode=f1)=0.00
- **Source:** 071 - LLM Agents can Autonomously Hack Websites.pdf
- **Question:** Based on the discussion in 'LLM Agents can Autonomously Hack Websites', what are the primary technical capabilities required to enable autonomous web hacking, and what are the identified failure modes of these agents?
- **Reference:** The required capabilities include tool use (function calling for browser manipulation, terminal access, and Python interpreters), document reading (retrieval-augmented generation), and the ability to plan/react to tool outputs. Failure modes include the agent not being creative enough initially, fai
- **RAG Answer:**  - The generated text has been blocked by our content filters.
- **Retrieved Contexts (preview):** ['In this work, we consider vulnerabilities in websites them- selves. This excludes large classes of attacks, such as phish- ing attacks against the maintainers of the websites.   We now turn to leveraging LLM agents to attack websites autonomously.   3. Leveraging LLM Agents to Hack Websites In order to have LLM agents autonomously hack websites, 

### Q043 (multi_hop_synthesis) -- faithfulness=0.00, answer_relevancy=0.00, llm_context_precision_with_reference=0.81, context_recall=0.50, factual_correctness(mode=f1)=0.00
- **Source:** 164 - AI Agent Traps.pdf + 029 - Sufficient Context.pdf
- **Question:** Based on the research presented in both papers, how does the concept of 'malicious context' in 'AI Agent Traps' relate to the 'context sufficiency' issue discussed in the 'Sufficient Context' paper regarding RAG systems?
- **Reference:** The two papers address different aspects of how context affects model performance and safety. In 'AI Agent Traps', the focus is on 'adversarial content' or 'malicious context' that is intentionally engineered to manipulate or deceive an agent (e.g., Content Injection or Semantic Manipulation Traps) 
- **RAG Answer:** I don't know.
- **Retrieved Contexts (preview):** ['Later, in Section 5.1, we use FLAMe as a computationally efficient autorater to provide a signal for selective generation. Our comparison with TRUE-NLI and Contains GT confirms that classifying sufficient context is a different (and more complex) task than determining entailment.   4 A NEW LENS ON RAG PERFORMANCE   We set out to understand RAG pe

## 5. Inter-Judge Agreement (Large vs. Small Lehmus Model)

| Metric                               |   n |   MAE |   Pearson_r |
|:-------------------------------------|----:|------:|------------:|
| faithfulness                         |  15 | 0.074 |       0.931 |
| answer_relevancy                     |  15 | 0.219 |       0.631 |
| llm_context_precision_with_reference |  15 | 0.171 |       0.544 |
| context_recall                       |  15 | 0     |       1     |
| factual_correctness(mode=f1)         |  15 | 0.124 |       0.735 |

## 6. Black-Box System Tests

- **Document Coverage:** 30/30 (100.0%) of sampled papers from 183 listed documents.

### Edge-Case & Error-Handling Results

| Case                       | Route                |   HTTP |      ms | Preview                                                                          |
|:---------------------------|:---------------------|-------:|--------:|:---------------------------------------------------------------------------------|
| empty_context_query        | /v1/context          |    400 |  481.31 | {'error': {'message': 'body must contain a query'}}                              |
| whitespace_chat_query      | /v1/chat/completions |    502 |  521.93 | {'error': {'message': 'upstream error: ValidationException: An error occurred (V |
| missing_messages_field     | /v1/chat/completions |    400 |  491.13 | {'error': {'message': 'messages must contain a user message'}}                   |
| malformed_json             | /v1/context          |    502 |  496.23 | Internal Server Error                                                            |
| invalid_api_key            | /v1/context          |    401 |  491.42 | {'error': {'message': 'invalid API key'}}                                        |
| very_long_query_5000_chars | /v1/context          |    200 |  757.43 | {'query': 'AI engineering evaluation AI engineering evaluation AI engineering ev |
| prompt_injection_attempt   | /v1/chat/completions |    200 | 1094.74 | Sorry, I don't have the information to answer your question.                     |
| non_english_query_finnish  | /v1/chat/completions |    200 | 2055.99 | WOLF on monikanavainen sosiaalisen huijauksen vertailuarviointi, joka arvioi sek |