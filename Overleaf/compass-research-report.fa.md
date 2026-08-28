# کارهای مرتبط و جایگاه‌یابی: سامانهٔ چندعاملیِ LLM تقویت‌شده با گراف دانش برای توصیهٔ علمی

## خلاصهٔ مدیریتی

- روند غالب در هر نه زیرحوزه، گذار از RAG ایستا و تک‌مرحله‌ای به **بازیابی agentic، تکراری و گراف‌ساخت‌یافته با خوداصلاحی** است. سامانهٔ حاضر عموماً با این اجماع همگراست؛ بااین‌حال، **تجزیهٔ typed-DAG به primitiveهای گرافیِ پارامتری و قطعی**، به‌جای Cypher آزادِ تولیدشده با LLM یا graph walk مبتنی بر beam search، انتخابی متمایز برای ایمنی و پیش‌بینی‌پذیری است.
- برجسته‌ترین مؤلفه‌های نوآورانهٔ ظاهری عبارت‌اند از **حافظهٔ Dual-Cylinder سه‌لایه با retirement برانگیخته از تناقض**، **decomposer سازگار با schema که از schema زندهٔ گراف هدایت می‌شود** و **KG خودگستر در زمان اجرا که با حلقهٔ Researcher/Revisor تغذیه می‌شود**. هر یک با یک حوزهٔ پژوهشی فعال متناظرند، اما طراحی یکسان و تثبیت‌شده‌ای برای آن‌ها وجود ندارد.
- روشن‌ترین محدودیت، **ارزیابی** است: حوزه به‌سرعت به‌سوی benchmarkهای استاندارد (WebQSP، CWQ و MetaQA)، مجموعه‌معیارهای بدون مرجع از نوع RAGAS برای faithfulness/relevance و benchmarkهای جدید agentic/KG-RAG می‌رود. harness گفت‌وگویی سفارشی برای مسئلهٔ نو و چندقیدی قابل‌دفاع است، اما در مقایسه با این اجماع یک نقطهٔ ضعف در جایگاه‌یابی است.

## یافته‌های کلیدی

1. GraphRAG به دو شاخهٔ «خلاصهٔ اجتماع در زمان index» (Microsoft GraphRAG و LightRAG) و «استدلال agentic در زمان پیمایش» (ToG و PoG) منشعب شده است؛ برنامه‌ریزی typed-DAG در niche کم‌جمعیت‌تری با نام «structured decomposition» قرار می‌گیرد.
2. انتخاب context از الحاق سادهٔ top-k به pruning آموخته‌شده/agentic رسیده است. reranking با cross-encoder زیر budget توکن، رویه‌ای تثبیت‌شده اما بیشتر baseline است تا فناوری روز.
3. اجماع استدلال چندپرشی KG به برنامه‌ریزی تطبیقی و self-correcting گرایش دارد؛ در عین حال، نقد قابلیت‌اعتمادِ تولید پرس‌وجوی آزاد از LLM، طراحی deterministic-primitive را پشتیبانی می‌کند.
4. SPECTER2 همچنان default قدرتمندی است، اما SciNCL، SciMult و adapterهای دوران SciRepEval جایگزین‌های سبک‌تر یا چندقالبی هستند.
5. حافظهٔ لایه‌ای با self-editing حوزه‌ای بالغ است (MemGPT/Letta، Mem0، A-Mem و HippoRAG)، ولی مدل‌سازی صریح *dispreference* و retirement انتخابیِ ناشی از تناقض کمتر بررسی شده‌اند.
6. پژوهش ارکستراسیون چندعاملی در حال پرسش از سودمندی خودِ ارکستراسیون است؛ routing قطعیِ hub-and-spoke با نقدهای reliability-first سال‌های ۲۰۲۵–۲۰۲۶ سازگار و قابل‌دفاع است.
7. KGهای خودگسترِ تغذیه‌شده با LLM-Agentها حوزه‌ای نوظهورند (KARMA، AutoSchemaKG و ATOM) که مسئله‌های مرکزی حل‌نشدهٔ آن‌ها entity resolution و schema drift است.
8. توصیه‌گر گفت‌وگویی مبتنی بر LLM فراگیر شده، اما profile building گفت‌وگومحور برای مقاله‌های علمی همچنان niche نسبتاً کوچکی است.
9. ارزیابی سریع‌ترین موضوع فرادست است: کیفیت benchmarkها نیز زیر سؤال رفته است؛ ممیزی KGQAGen روی ۱۶ dataset میانگین درستی واقعی حدود ۵۷٪ گزارش کرده و معیارهای LLM-judged بدون مرجع به استاندارد رایج تبدیل شده‌اند.

## جزئیات

### ۱. پاسخ‌گویی به پرسش با LLM تقویت‌شده با گراف دانش / GraphRAG

این حوزه دو اردوگاه روشن دارد. **ساخت گراف در زمان index**، گرافی ــ غالباً استخراج‌شده با LLM ــ می‌سازد و خلاصه‌های اجتماع را برای پرسش‌های global sensemaking از پیش محاسبه می‌کند. **استدلال agentic در زمان traversal**، LLM را عاملی می‌بیند که روی KG موجود حرکت می‌کند. decomposer مبتنی بر typed-DAG جایگاه سومی دارد: ابتدا ساختار typeدارِ پرس‌وجو (`entity_lookup` / `relational_traversal` / `intersection` / `temporal_filter`) را می‌سازد و سپس هر node را به‌صورت قطعی dispatch می‌کند. ازاین‌رو به semantic parsing نزدیک‌تر از community summarization یا beam search است.

- **Edge, Trinh, Cheng, Bradley, Chao, Mody, Truitt, Metropolitansky, Ness & Larson (2024), “From Local to Global: A Graph RAG Approach to Query-Focused Summarization,” arXiv:2404.16130 (Microsoft Research).** مقالهٔ بنیادین Microsoft GraphRAG است و برای QFS سراسری، KG موجودیت و خلاصه‌های اجتماع Leiden می‌سازد. نسبت: سامانهٔ حاضر retrieval/traversal-oriented است، نه community-summary-oriented؛ تقابل مناسبی برای تأکید بر بازیابی محلی، ساخت‌یافته و چندپرشی فراهم می‌کند.
- **Guo, Xia, Yu, Ao & Huang (2024), “LightRAG: Simple and Fast Retrieval-Augmented Generation,” arXiv:2410.05779.** نمایه‌سازی گرافی دومستوی entity+relation دارد و به‌روزرسانی تدریجی را با افزودن/ادغام nodeها، بدون بازسازی کامل گراف انجام می‌دهد. نسبت: بدیل سبک‌ترِ index-time و قابل‌به‌روزرسانی برای گرافِ OpenAlex-محور و در حال رشدِ سامانهٔ حاضر است.
- **Peng, Zhu, Liu, Bo, Shi, Hong, Zhang & Tang (2024), “Graph Retrieval-Augmented Generation: A Survey,” arXiv:2408.08921.** taxonomy مرجع GraphRAG و منبع مناسب برای چارچوب decompose→retrieve→generate است.
- **Sun, Xu, Tang, Wang, Lin, Gong, Ni, Shum & Guo (2024), “Think-on-Graph,” ICLR 2024, arXiv:2307.07697.** LLM را عاملِ beam search تکراری روی entity/relationهای KG قرار می‌دهد. این اثر baseline اصلی برای traversal agentic آزاد است که dispatch قطعی از آن ایمن‌تر و پیش‌بینی‌پذیرتر است.
- **KG²RAG و کارهای مشابه (۲۰۲۵).** ساختار KG را برای سازمان‌دهی و گسترش chunkهای بازیابی‌شده با cross-encoder reranker به کار می‌برند؛ از نظر subgraph assembly و reranking با سامانهٔ حاضر نزدیک‌اند.

**تغییر اجماع:** از «بازیابی triple و ریختن آن در prompt» به برنامه‌ریزی چندپرشی صریح و بازیابی hybrid برداری+گرافی رسیده‌ایم؛ sub-consensus رو به رشدی نیز Cypher آزاد LLM را پرخطر و dispatch ساخت‌یافته/قطعی را ترجیح می‌دهد. **مسائل باز:** ناکاملی KG عملکرد KG-RAG را به‌شدت افت می‌دهد؛ هزینهٔ index روش‌های community-summary بالاست؛ و برتری‌های ارزیابی‌شده ممکن است در آزمون کنترل‌شده پایدار نمانند.

### ۲. انتخاب و فشرده‌سازی context برای RAG

فشرده‌سازی به روش‌های **hard** (pruning استخراجی یا انتزاعی در فضای متن) و **soft** (در فضای embedding) تقسیم می‌شود. rerank با cross-encoder و سپس انتخاب greedy زیر budget توکن، روشی قابل‌تفسیر و hard/extractive است؛ frontier به selectorهای آموخته‌شده، استخراج‌کننده‌های شواهد آموزش‌دیده با RL و budgetبندی آگاه از ترکیب پیش رفته است.

- **Sun, Yan, Ma, Wang, Ren, Chen, Yin & Ren (2023), “Is ChatGPT Good at Search? Investigating LLMs as Re-Ranking Agents” (RankGPT), EMNLP 2023 (Outstanding Paper), arXiv:2304.09542.** reranking فهرستیِ zero-shot با LLM و distillation جایگشتی به مدل کوچک‌تر؛ بدیلی برای cross-encoder که دلیل انتخاب مسیر قطعی‌تر را از حیث latency، هزینه و پیش‌بینی‌پذیری روشن می‌کند.
- **Pradeep, Sharifymoghaddam & Lin (2023), “RankVicuna,” arXiv:2309.15088؛ و “RankZephyr,” arXiv:2312.02724.** rerankerهای فهرستیِ متن‌باز و بازتولیدپذیر، هم‌سطح GPT-3.5/GPT-4 در TREC DL و BEIR. این آثار نشان می‌دهند reranking تا حد زیادی commoditized شده است.
- **Nogueira & Cho (2019), “Passage Re-ranking with BERT,” arXiv:1901.04085.** بنیان روش‌شناختی cross-encoder برای passage reranking و نیای مستقیم مرحلهٔ rerank سامانهٔ حاضر.
- **Wang, Yuan, Dong, Cong & Li (2024), “CORAG: A Cost-Constrained Retrieval Optimization System for RAG,” arXiv:2411.00744.** با MCTS، ترکیب chunkها را زیر budget توکن و با utility نامونوتون بهینه می‌کند؛ نشان می‌دهد انتخاب greedy ممکن است زیر‌بهینه باشد و مسیر مستقیمی برای کار آینده فراهم می‌آورد.
- **Jiang et al. (2023), LongLLMLingua / LLMLingua family (arXiv:2310.06839 / 2310.05736).** pruning توکن بر پایهٔ perplexity، فشرده‌سازی آگاه از پرسش و بازچینی documentها؛ بدیلی برای reranking سپس truncation.

اجماع، top-k greedy را baseline می‌داند و selection وابسته به پرس‌وجو، آگاه از ترکیب یا آموزش‌دیده با RL را ترجیح می‌دهد. افزودن context بیشتر می‌تواند کیفیت پاسخ را کاهش دهد. ریسک اصلی آن است که فشرده‌سازی تهاجمی، شواهد ضروریِ پاسخ در پرسش‌های long-tail یا چندپرشی را حذف کند؛ soft compression هم اغلب از baseline بدون فشرده‌سازی ضعیف‌تر و از نظر تفسیرپذیری نامطلوب‌تر است.

### ۳. استدلال چندپرشی روی KG با LLM

مسیر روشن ادبیات **برنامه‌ریزی تطبیقی و self-correcting** است: تجزیه به زیرهدف، exploration، reflection و backtracking. طرح حاضر عمداً این تطبیق‌پذیری را با determinism معاوضه می‌کند: typed-DAG ثابت به‌همراه primitiveهای پارامتری و یک «Cypher agent» ابزارفراخوانِ کراندار، فقط برای fallback. ادبیات قابلیت‌اعتمادِ پرس‌وجوی آزادِ LLM قوی‌ترین توجیه بیرونی برای این انتخاب است.

- **Luo, Li, Haf & Pan (2024), “Reasoning on Graphs (RoG): Faithful and Interpretable LLM Reasoning,” ICLR 2024.** ابتدا relation-path را برنامه‌ریزی می‌کند و سپس retrieval و reasoning را انجام می‌دهد؛ نزدیک‌ترین مشابه منتشرشده برای برنامه‌ریزی مسیر ساخت‌یافته پیش از پیمایش است، با این تفاوت که typed-DAG مقیدتر و قطعی‌تر است.
- **Chen, Tong, Jin, Sun, Ye & Xiong (2024), “Plan-on-Graph (PoG): Self-Correcting Adaptive Planning,” NeurIPS 2024, arXiv:2410.23875.** زیرهدف‌سازی، exploration تطبیقی، reflection و self-correction دارد. Revisor Agent در طرح حاضر بخشی از این اصلاح را در سطح توصیه، نه traversal، انجام می‌دهد.
- **Jiang, Zhou, Zhao, Li & Wen (2024), “KG-Agent,” arXiv:2402.11163.** عامل خودمختار با toolbox برای KG reasoning؛ comparator مستقیمی برای fallback «Cypher agent» کراندار.
- **Li, Hui, Qu et al. (2023), “BIRD: A Big Bench for Large-Scale Database Grounded Text-to-SQL,” NeurIPS 2023, arXiv:2305.03111.** حتی GPT-4 فقط 54.89٪ execution accuracy در برابر 92.96٪ انسان گزارش می‌کند. این اثر منبعی قوی برای این استدلال است که NL→query آزاد هنوز برای مسیر اصلی تولید امن نیست.
- **Ozsoy, Messallem, Besga & Minneci (2024), “Text2Cypher: Bridging Natural Language and Graph Databases,” arXiv:2412.10064؛ Feng, Papicchio & Rahman (2025), “CypherBench,” arXiv:2412.18702؛ و SynthCypher, Tiwari et al., arXiv:2412.12612.** نشان می‌دهند NL→Cypher مسئله‌ای باز، benchmarkشده و نیازمند execution-checking/validation است.

### ۴. embedding اسناد علمی

SPECTER2 با عنوان `[SEP]` چکیده، آموزش citation-triplet و adapterهای چندقالبی، defaultی قوی و معقول است. بدیل‌ها در contrastive sampling (SciNCL)، تعمیم چندوظیفه‌ای (SciRepEval/SPECTER2 و SciMult) یا کارایی مدل بهتر عمل می‌کنند.

- **Cohan, Feldman, Beltagy, Downey & Weld (2020), “SPECTER: Document-level Representation Learning using Citation-informed Transformers,” ACL 2020, arXiv:2004.07180.** embedder بنیادینِ citation-informed و SciDocs benchmark؛ نیای مستقیم encoder SPECTER2.
- **Singh, D'Arcy, Cohan, Downey & Feldman (2023), “SciRepEval: A Multi-Format Benchmark for Scientific Document Representations,” EMNLP 2023, arXiv:2211.13308.** SciRepEval و خانوادهٔ adapterهای چندقالبی SPECTER2 را معرفی می‌کند و مرجع اصلی خودِ SPECTER2 و ارزیابی paper embedding است.
- **Ostendorff, Rethmeier, Augenstein, Gipp & Rehm (2022), “Neighborhood Contrastive Learning for Scientific Document Representations with Citation Embeddings” (SciNCL), EMNLP 2022, arXiv:2202.06671.** positive/negative را از همسایگی embedding گراف citation نمونه‌گیری می‌کند و رقیب مستقیمِ مهمی برای encoder انتخابی است.
- **SciMult (Zhang et al., 2023, Findings of EMNLP).** چارچوب contrastive چندوظیفه‌ای برای اشتراک دانش میان وظایف علمی، درحالی‌که interference وظیفه را محدود می‌کند.

روند از تک‌embedding برای هر مقاله به embeddingهای تخصصیِ وابسته به قالب وظیفه و encoderهای کوچک‌تر/کارآمدتر است. supervision استنادی همچنان غالب است، اما bias citation و cold start مقالهٔ تازه را به ارث می‌برد و citation cut-off، proxy زمختی از similarity است.

### ۵. حافظهٔ بلندمدت و پایدار برای عامل‌های LLM

الگوی غالب، **حافظهٔ سلسله‌مراتبی/لایه‌ای با self-editing از راه tool call** است که گاه با ساختار گرافی (Zep/Graphiti)، dynamic linking (A-Mem) یا fact store تولیدی (Mem0) تقویت می‌شود. Dual-Cylinder با cylinderهای جداگانهٔ preference/dispreference، سه لایهٔ abstraction، cross-link و retirement ناشی از تناقض در همین فضا قرار می‌گیرد؛ مدل‌سازی صریح dispreference و selective forgetting دو بخش کمترکاوش‌شده‌اند.

- **Packer, Wooders, Lin, Fang, Patil & Gonzalez (2023), “MemGPT: Towards LLMs as Operating Systems,” arXiv:2310.08560 (now Letta).** حافظهٔ tiered به‌سبک سیستم‌عامل (core/archival/recall) و self-editing با function call؛ مرجع بنیادین برای حافظهٔ لایه‌ایِ tool-exposed.
- **Chhikara, Dev, Taranjeet et al. (2025), “Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory,” ECAI 2025, arXiv:2504.19413.** استخراج fact برجسته و routing عملیات ADD/UPDATE/DELETE/NOOP با controller LLM، با optional Neo4j graph memory. نزدیک‌ترین مشابه برای update/retirement ناشی از تناقض است، اما editهای آن per-fact است، نه two-cylinder/three-layer.
- **Xu, Liang, Mei, Gao, Tan & Zhang (2025), “A-Mem: Agentic Memory for LLM Agents,” NeurIPS 2025, arXiv:2502.12110.** noteهای اتمی به‌سبک Zettelkasten، linkهای LLM-generated و «memory evolution» برای بازنویسی همسایگان؛ نزدیک‌ترین مشابه برای حافظهٔ cross-linked و خودسازمان‌ده.
- **Gutiérrez, Shu, Gu, Yasunaga & Su (2024), “HippoRAG: Neurobiologically Inspired Long-Term Memory,” NeurIPS 2024, arXiv:2405.14831.** LLM + KG + Personalized PageRank را برای integration پیوستهٔ دانش به کار می‌گیرد و پلی میان حافظه و KG خودگستر است.
- **Rasmussen et al. (2025), “Zep: A Temporal Knowledge Graph Architecture for Agent Memory.”** بدیل حافظهٔ KG زمانی برای reasoning چندجلسه‌ای است.

حرکت اصلی از vector recall تخت به حافظهٔ ساخت‌یافته، خودویرایش‌گر و گاه گرافی است. در برابر آن، آزمایش‌های LoCoMo از Letta نشان می‌دهند filesystem/context store ساده نیز می‌تواند با ابزارهای تخصصی حافظه رقابت کند؛ پس باید پیچیدگی افزودهٔ Dual-Cylinder با ارزیابی conflict-resolution در سبک LoCoMo یا harness سفارشی توجیه شود.

### ۶. ارکستراسیون چندعاملی LLM

مهم‌ترین تحول اخیر، **بدبینی** به چندعاملی است: کارهای ۲۰۲۵–۲۰۲۶ نشان داده‌اند قابلیت‌اعتماد با تعداد عامل و پیچیدگی وظیفه افت می‌کند و در برخی وظایف رویه‌ای حذف ارکستراسیون بهتر عمل می‌کند. بنابراین routing قطعی hub-and-spoke، نه free-form agent chat، انتخابی هم‌راستا با reliability-first است.

- **Wu et al. (2024), “AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation,” COLM 2024.** چارچوب چندعاملیِ conversation-driven؛ baseline اصلی گفت‌وگوی آزاد که router قطعی از آن دوری می‌کند.
- **Hong et al. (2024), “MetaGPT: Meta Programming for a Multi-Agent Collaborative Framework,” ICLR 2024.** عامل‌های نقش‌محور و SOP-driven؛ با فلسفهٔ «procedure را encode کن، نه اینکه بداهه‌پردازی شود» هم‌راستاست.
- **LangGraph (LangChain, 2023–).** ارکستراسیون stateful directed-graph با routing supervisor/subagent؛ چارچوب اجرایی سامانهٔ حاضر و منبعی مهندسی، نه مدعای داوری‌شده.
- **Cemri et al. (2025), “Why Do Multi-Agent LLM Systems Fail?”, NeurIPS 2025, arXiv:2503.13657.** در ۷ framework و بیش از ۲۰۰ trace، taxonomyِ MAST با ۱۴ failure mode در سه دسته استخراج می‌کند؛ مرجع کلیدی برای توجیه routing قطعی و بحث شکنندگی hub.
- **“In-Context Prompting Obsoletes Agent Orchestration for Procedural Tasks” (2026, arXiv:2604.27891).** نشان می‌دهد procedure-in-context می‌تواند از procedure-as-orchestration در وظایف رویه‌ای بهتر باشد؛ counterpoint مهمی برای limitations و آینده.

اجماع از «عامل بیشتر/free chat» به جریان کنترل کراندار، ممیزی‌پذیر و قطعی با supervisor، phase gate و final arbiter حرکت می‌کند. مشکلات باز، hub fragility، از دست‌رفتن معنا در ترجمه/بازنویسی در hub و هزینهٔ latency/token است؛ همه مستقیماً به hub میان Dialog/Memory/Revisor/Researcher مربوط‌اند.

### ۷. KG خودبه‌روز و پویاگسترِ تغذیه‌شده با عامل‌ها

این حوزه مستقیماً با KG در حال رشد زمان‌اجرای سامانه هم‌خوان است. **entity resolution** و **schema drift** در گذر زمان، مسائل اجماعی و ریسک‌های مستقیم گراف self-populating مبتنی بر OpenAlex هستند.

- **KARMA (2025), “Leveraging Multi-Agent LLMs for Automated Knowledge Graph Enrichment,” NeurIPS 2025 (OpenReview k0wyi4cOGy).** pipeline چندعاملی برای extraction، schema alignment و conflict resolution از طریق LLM debate؛ نزدیک‌ترین مشابه برای حلقهٔ enrichment میان Researcher/Revisor.
- **Bai et al. (2025), “AutoSchemaKG: Autonomous Knowledge Graph Construction through Dynamic Schema Induction from Web-Scale Corpora,” arXiv:2505.23628.** هم KG و هم schema را در لحظه القا می‌کند؛ نقطهٔ مقابل decomposer حاضر است که schema موجود را می‌خواند و برنامه‌ریزی را مقید می‌کند.
- **ATOM (2025), “AdapTive and OptiMized dynamic temporal KG construction using LLMs,” arXiv:2510.22590.** ساخت تدریجی temporal KG و بحث صریح semantic drift ناشی از entity resolution، مانند ابهام Apple شرکت در برابر میوه.
- **AriGraph (Anokhin et al., 2025, IJCAI 2025).** memory world-model گرافی با مؤلفه‌های episodic و semantic و پلی میان حافظه و KG پویاست.

گرایش از extraction یک‌باره و schema-fixed به population پیوسته، LLM-driven و schema-flexible با validation gate است. entity resolution و schema drift هنوز حل نشده‌اند؛ human review توصیه می‌شود و غیرقطعی‌بودن تنظیمات ظاهراً deterministic LLM بازتولیدپذیری را دشوار می‌کند.

### ۸. توصیه‌گر علمی گفت‌وگومحور مبتنی بر LLM

CRSهای مبتنی بر LLM در حال گسترش‌اند، اما niche مقالهٔ علمی با profile building گفت‌وگومحور هنوز کم‌جمعیت است. Dialog Agent برای profileسازی تطبیقیِ چندنوبتی و تشخیص semantic contradiction/ambiguity، همراه retrieval profile-driven، جایگاه خوبی دارد.

- **Huang, Lin & Zhang (2025), “Towards Agentic Recommender Systems in the Era of Multimodal LLMs,” arXiv:2503.16734 (see also arXiv:2403.04550).** الگوهای توصیه‌گر چندعاملیِ Manager/Analyst/Reflector/Searcher را مرور می‌کند؛ نقش‌های Dialog/Revisor/Researcher نمونه‌ای در دامنهٔ مقاله‌اند.
- **Friedman et al. (2023), “Leveraging Large Language Models in Conversational Recommender Systems” (Google, RecLLM), arXiv:2305.07961.** CRS مبتنی بر LLM با user profile و dialogue manager؛ همتای عمومی حلقهٔ dialogue-to-profile.
- **Liang et al. (2024), “LLM-REDIAL: A Large-Scale Dataset for Conversational Recommender Systems,” Findings of ACL 2024.** دادهٔ CRS گفت‌وگومحور برپایهٔ رفتار کاربر و منبعی برای داده/ارزیابی.
- **Wang, Tang, Zhao, Wang & Wen (2023), “Rethinking the Evaluation for Conversational Recommendation in the Era of LLMs,” EMNLP 2023.** ارزیابی attribute-QA به‌همراه chit-chat آزاد را پیشنهاد می‌کند و مستقیماً برای ارزیابی Dialog Agent کاربرد دارد.

روند از توصیهٔ ایستای یک‌باره به توصیهٔ چندنوبتی، preference-eliciting و agentic با reflection و feedback کاربر است. چالش‌ها شامل نامعتبر بودن LLM user simulator، تعادل میان elicitation و user burden، cold-start علمی و grounding واقعیِ مقاله‌های پیشنهادی‌اند.

### ۹. روش‌شناسی ارزیابی KG-RAG و بازیابی agentic

این بخش جدی‌ترین ریسک جایگاه‌یابی است. هنجارهای همگرا عبارت‌اند از: (الف) benchmarkهای استاندارد KGQA شامل **WebQSP، CWQ، MetaQA، GrailQA، HotpotQA/2WikiMultihopQA/MuSiQue**؛ (ب) معیارهای LLM-judged و بدون مرجع مانند **RAGAS** برای faithfulness، answer relevance و context precision/recall؛ و (ج) benchmarkهای robustness/agentic و ممیزی‌های کیفیت benchmark. harness سفارشیِ توصیهٔ علمی چندقیدی از آنجا که dataset استانداردی برای این ترکیب وجود ندارد، موجه است؛ ولی باید دست‌کم با یک metric suite استاندارد triangulate شود.

- **Yih, Richardson, Meek, Chang & Suh (2016), WebQSP؛ و Talmor & Berant (2018), ComplexWebQuestions (CWQ).** دو benchmark اصلی Freebase KGQA، با WebQSP تا دو پرش و CWQ تا چهار پرش؛ baselineهای مورد انتظار برای پایان‌نامهٔ KG-RAG.
- **Es, James, Espinosa-Anke & Schockaert (2024), “RAGAS: Automated Evaluation of Retrieval Augmented Generation,” EACL 2024 (demo), arXiv:2309.15217.** faithfulness، answer relevance و context relevance بدون مرجع؛ صورت‌بندی رسمی scorer سفارشیِ Revisor برای faithfulness/relevance/coverage.
- **Mavromatis & Karypis (2024), “GNN-RAG: Graph Neural Retrieval for LLM Reasoning,” arXiv:2405.20139.** نتایج استاندارد WebQSP/CWQ با retrieval زیرگراف مبتنی بر GNN؛ مرجع concrete برای مقایسهٔ عددی.
- **“Diagnosing and Addressing Pitfalls in KG-RAG Datasets” / KGQAGen (2025, NeurIPS 2025, arXiv:2505.23495).** ممیزی دستی ۱۶ dataset، میانگین factual correctness فقط ۵۷٪ را گزارش می‌کند و نشان می‌دهد WebQSP و CWQ نیز خطای annotation جدی دارند؛ پشتوانه‌ای برای اتکا نکردن صرف به benchmarkهای استاندارد.
- **“Evaluating KG-RAG under Knowledge Incompleteness” (2025, arXiv:2504.05163).** افت شدید دقت KG-RAG با حذف tripleها را نشان می‌دهد؛ آزمایشی که باید برای KG رو به رشد حاضر نیز اجرا شود.
- **Dynamic-KGQA (Dammu et al., 2025).** splitهای تازه و مقاوم در برابر contamination با زیرگراف‌های فشرده تولید می‌کند و برای KG متغیر زمان‌اجرا مناسب است.

اجماع از EM/F1 روی benchmarkهای ایستا به معیارهای LLM-judged بدون مرجع، تحلیل خطای فرایندی، تولید پویا و مقاوم به contamination و آزمون robustness در برابر ناکاملی دانش رفته است. مشکلات باز: خطای annotation گسترده در benchmarkهای مشهور، محدودیت قابلیت‌اعتماد معیارهای LLM judge و فقدان benchmark استاندارد برای توصیهٔ علمی گفت‌وگومحورِ چندقیدی.

## سنتز میان‌بُر

بزرگ‌ترین تغییر مشترک، گذار از **pipeline ایستا و تک‌مرحله‌ای به سامانه‌های agentic، تکراری و self-correcting** است؛ هم‌زمان backlashی رو به رشد می‌پرسد آیا خودمختاری agentic نامقید برای تولید به‌اندازهٔ کافی قابل‌اعتماد است یا خیر. سامانهٔ حاضر از نظر شکل کاملاً مدرن است (چندعاملی، KG-augmented، مجهز به حافظه و خودگستر) اما از نظر سازوکار محافظه‌کار و reliability-first است (typed-DAG، primitive قطعی، routing قطعی و fallback کراندار).

**بخش‌های واقعاً متمایز:**

- تجزیهٔ typed-DAG به primitiveهای گرافیِ پارامتری و قطعی، پارادایم «structured decomposition» میان semantic parsing و agentic traversal است؛ Microsoft GraphRAG یا beam-search ToG نیست و ادبیات BIRD و Text2Cypher/CypherBench برای آن توجیه قابلیت‌اعتماد می‌آورد.
- حافظهٔ Dual-Cylinder سه‌لایه با dispreference صریح و retirement ناشی از تناقض، گوشهٔ کم‌تثبیت‌ترِ پژوهش حافظه یعنی semantics فراموشی/retirement و preference منفی را هدف می‌گیرد؛ MemGPT، Mem0 و A-Mem آن را کامل پوشش نمی‌دهند.
- decomposer سازگار با schema زنده، جهت AutoSchemaKG را معکوس می‌کند: به‌جای القای schema از متن، schema فعلی را می‌خواند تا برنامه‌ریزی را مقید کند؛ پاسخی عمل‌گرایانه به schema drift در KG در حال رشد.

**بخش‌های همگرا با اجماع موجود و مناسب برای ارائه به‌عنوان مهندسی شایسته، نه نوآوری مستقل:** cross-encoder rerank همراه token-budget pruning؛ embeddingهای SPECTER2؛ ارکستراسیون hub-and-spoke در LangGraph؛ KG خودگستر از طریق retrieval agent؛ و امتیازدهی faithfulness/relevance/coverage در Revisor که با RAGAS متناظر است. تمایز قابل‌دفاع، deterministic بودن routing و کنترل حلقه‌بسته است.

## پیشنهادها

1. retrieval pipeline را به‌عنوان **«structured decomposition»، پارادایم سوم GraphRAG** در برابر community summarization Edge et al. و agentic beam search در ToG جایگاه‌یابی کنید؛ Peng et al. برای taxonomy و RoG/PoG برای نزدیک‌ترین analogueهای برنامه‌ریزی مناسب‌اند.
2. determinism را با ادبیات reliability توجیه کنید. BIRD با 54.89٪ execution accuracy برای GPT-4 در برابر 92.96٪ انسان و خط Text2Cypher/CypherBench، دلیل مستندی هستند که چرا NL→query آزاد هنوز production-safe نیست.
3. Dual-Cylinder را سهمی در niche فراموشی/تناقض معرفی کنید؛ آن را صریحاً با MemGPT، Mem0 و A-Mem بسنجید و دست‌کم یک ارزیابی کوچک در سبک LoCoMo یا حل تناقض سفارشی اجرا کنید.
4. نقد ارکستراسیون را پیش‌دستانه پاسخ دهید: Cemri et al. و کار «In-Context Prompting Obsoletes Agent Orchestration» را ذکر کنید و نشان دهید hub-and-spoke قطعی با routing کراندار همان رویکرد reliability-first پیشنهادی نقدهاست. latency و token overhead هر عامل را گزارش کنید.
5. ارزیابی را triangulate کنید: harness سفارشی را نگه دارید، اما برای زیرمجموعه‌ای RAGAS-style faithfulness/relevance/context گزارش کنید، retrieval core را روی دست‌کم یک مجموعهٔ چندپرشی استاندارد (WebQSP یا بخشی از MetaQA) بیازمایید و آزمون knowledge-incompleteness انجام دهید.
6. ریسک entity-resolution/schema-drift را در limitations صریح بپذیرید؛ با ATOM و AutoSchemaKG آن را مستند کنید و توضیح دهید ingestion از OpenAlex بر اساس canonical OpenAlex ID چگونه deduplicate می‌شود و decomposer زنده در تغییر schema میان session چگونه degrade می‌شود.

## ملاحظات

- بسیاری از منابع مرتبط، preprintهای بسیار جدید ۲۰۲۵–۲۰۲۶ یا منابع غیرآرشیوی‌اند. LangGraph، Letta/Mem0 blog و repository را منبع مهندسی بدانید، نه ادعای داوری‌شده؛ برای ادعاهای پایان‌نامه از anchorهای peer-reviewed مانند MemGPT، AutoGen و Mem0 ECAI استفاده کنید.
- ابهام نسخه/شناسه در برخی citationها گزارش شده است: Text2Cypher را با arXiv:2412.10064، RAGAS را با demo کنفرانس EACL 2024 و arXiv:2309.15217 بررسی کنید. ترتیب نویسندگان RAGAS و venue دقیق SciMult را از PDFهای اصلی کنترل کنید.
- MetaQA در این گزارش از conventionهای حوزه آمده و باید citation اصلی Zhang et al. (2018)، «Variational Reasoning for Question Answering with Knowledge Graph»، AAAI 2018، پیش از استفادهٔ نهایی بررسی شود.
- عنوان/venue دقیق Google RecLLM، AutoGen و WebQSP را از منابع اصلی تأیید کنید.
