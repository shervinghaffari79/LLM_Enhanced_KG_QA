# کارهای مرتبط، فناوری روز و جایگاه‌یابی معماری: توصیهٔ علمیِ چندعاملی و تقویت‌شده با گراف دانش

این متن، نسخهٔ فارسیِ پاک‌سازی‌شده و ساخت‌یافتهٔ گزارش سوم است. اصطلاح‌های فنی، نام سامانه‌ها، نام پژوهشگران و نام مقاله‌ها به زبان اصلی نگه داشته شده‌اند تا بتوان از آن به‌عنوان context نهایی نگارش پایان‌نامه استفاده کرد.

## ۱. تولید زبان با گراف دانش (GraphRAG)

Knowledge-Graph-Augmented Retrieval-Augmented Generation یا GraphRAG، برای رفع محدودیت‌های factual و multi-hop reasoning در بازیابی برداریِ بدون ساختار، knowledge base ساخت‌یافته را با LLM ترکیب می‌کند. dense retrieval سنتی، مجموعهٔ document را passageهای منفصل می‌بیند و اغلب پیوندهای رابطه‌ای صریح میان منابع پراکنده را از دست می‌دهد. GraphRAGهای اولیه بر ساخت آفلاین گراف و Leiden community detection برای تولید خلاصه‌های top-down از پیکره متمرکز بودند؛ رویکردهای جدیدتر، subgraphهای محلیِ پویا و query-driven را در زمان پرس‌وجو استخراج می‌کنند.

Microsoft GraphRAG از گراف موجودیت و خلاصه‌های community برای پرسش‌های global استفاده می‌کند، درحالی‌که Think-on-Graph و کارهای هم‌خانواده، navigation چندپرشی روی KG را با LLM انجام می‌دهند. معماری هدف، میان این دو قرار می‌گیرد: پرسش ابتدا به DAG typeدار از primitiveهایی مانند `entity_lookup`، `relational_traversal`، `intersection` و `temporal_filter` تبدیل می‌شود و سپس هر مرحله با dispatcher قطعی اجرا می‌گردد. بنابراین، این معماری بیش از آنکه graph walk آزاد یا community summarization باشد، یک سامانهٔ semantic parsing و structured execution است.

**منابع و نسبت با معماری:**

- **Edge et al. (2024), “From Local to Global: A Graph RAG Approach to Query-Focused Summarization.”** نمونهٔ کلاسیک Microsoft GraphRAG و contrast مناسب برای تأکید بر بازیابی محلی و چندپرشیِ طرح حاضر.
- **Sun et al. (2024), “Think-on-Graph.”** LLM را برای انتخاب رابطه/موجودیت و پیمایش تکراری در حلقه می‌گذارد؛ در برابر primitiveهای اعتبارسنجی‌شده و قابل‌پیش‌بینی قرار می‌گیرد.
- **Luo et al. (2024), “Reasoning on Graphs (RoG).”** برنامهٔ رابطه‌ای را پیش از retrieval تولید می‌کند و نزدیک‌ترین سابقه برای decomposition-first reasoning است.
- **Chen et al. (2024), “Plan-on-Graph (PoG).”** planning تطبیقی، reflection و self-correction را وارد می‌کند؛ طرح هدف بخشی از این انعطاف را برای cost و reproducibility کنترل‌شده‌تر واگذار می‌کند.

اجماع از تزریق سادهٔ tripleها در prompt به برنامه‌ریزی چندپرشی و بازیابی hybrid گرافی+برداری حرکت کرده است. چالش‌های اصلی، ناکاملی KG، نویز یال‌های استخراج‌شده، هزینهٔ ساخت نمایه و تأخیر پیمایش تکراری‌اند. این چالش‌ها از انتخاب **هستهٔ قطعی همراه با fallback agentic محدود** پشتیبانی می‌کنند.

## ۲. انتخاب و فشرده‌سازی context در RAG

انتخاب context از top-k passage ساده به مسئلهٔ انتخاب evidence زیر budget توکن تبدیل شده است. passageهای مرتبط اما تکراری ممکن است کم‌فایده‌تر از شواهد مکملِ رتبه‌پایین‌تر باشند و فشرده‌سازی شدید می‌تواند bridge fact لازم برای پاسخ چندپرشی را حذف کند. به همین دلیل، روش‌های جدید از query-aware compression، sentence-level extraction، evidentiality، sufficiency checking و feedback از generator استفاده می‌کنند.

LongLLMLingua فشرده‌سازی prompt آگاه از پرسش را پیشنهاد می‌کند؛ EXIT از انتخاب extractive وابسته به context بهره می‌برد؛ ECoRAG کفایت شواهد فشرده‌شده را می‌سنجد و در صورت نیاز context را افزایش می‌دهد؛ و CORAG ترکیب chunkها را زیر budget هزینه بهینه می‌کند. در معماری هدف، cross-encoder reranking به‌همراه selection زیر token budget قابل‌تفسیر و مناسب است، اما باید به‌عنوان baseline قوی معرفی شود، نه لزوماً فناوری روز. مسیر آینده، مدل‌کردن marginal utility و وابستگی میان شواهد است.

## ۳. استدلال چندپرشی و ایمنی پرس‌وجوی گراف

در استدلال KG، شکاف مهم میان navigation کنترل‌شده توسط LLM و execution بیرونیِ محدودشده با plan LLM است. ToG، RoG، PoG و KG-Agent درجات متفاوتی از autonomy، exploration و reflection دارند. در مقابل، معماری هدف به LLM اجازه می‌دهد plan typeدار بسازد، اما تولید مستقیم queryهای Cypher را در مسیر عادی مجاز نمی‌داند و از primitiveهای پارامتریِ ثابت استفاده می‌کند.

این تصمیم با ادبیات reliability سازگار است. **BIRD: A Big Bench for Large-Scale Database Grounded Text-to-SQL** گزارش می‌کند که GPT-4 از نظر execution accuracy فاصلهٔ زیادی با انسان دارد. **Text2Cypher**، **CypherBench** و **SynthCypher** نیز نشان می‌دهند تبدیل natural language به formal query همچنان مسئله‌ای باز و نیازمند validation و execution checking است. بنابراین مزیت اصلی typed-DAG، syntax پیش‌بینی‌پذیر، هزینهٔ کراندار، قابلیت تکرار و امکان تحلیل امنیتی است؛ محدودیت آن کاهش expressivity و نیاز به fallback برای planهای خارج از زبان primitiveهاست.

## ۴. بازنمایی و embedding اسناد علمی

SPECTER2 با supervision استنادی، title+abstract و adapterهای task-format-specific، baselineی بسیار قابل‌دفاع برای سند علمی است. **SPECTER** پایهٔ citation-informed document representation را گذاشت و **SciRepEval** همراه SPECTER2 نشان داد که یک embedding واحد برای classification، ranking، regression و search بهینه نیست. **SciNCL** با contrastive sampling از همسایگی گراف citation و **SciMult** با contrastive learning چندوظیفه‌ای، بدیل‌های مهمی هستند.

نکتهٔ کلیدی آن است که citation proximity لزوماً semantic similarity یا research agenda مشترک نیست. embedding عنوان و abstract ممکن است روش و یافته‌های متن کامل را از دست بدهد و citationها نیز حامل signalهای محبوبیت، venue و زمان هستند. گسترش طبیعی آینده، multi-aspect representation برای topic، method، finding و citation/community و fusion وابسته به profile کاربر است.

## ۵. حافظهٔ بلندمدت عامل و profile ترجیحات

حافظهٔ عامل از history ساده یا vector recall به lifecycle فعال شامل construction، retrieval، update، deletion، conflict resolution و consolidation حرکت کرده است. **MemGPT/Letta** tierهای core، archival و recall را با tool call مدیریت می‌کند؛ **Mem0** factهای برجسته را استخراج و عملیات ADD/UPDATE/DELETE/NOOP را انجام می‌دهد؛ **A-Mem** noteهای اتمیِ cross-linked می‌سازد؛ **HippoRAG** حافظه را با KG و Personalized PageRank پیوند می‌دهد؛ و **Zep/Graphiti** حافظهٔ زمانی و گرافی ارائه می‌کنند.

در این زمینه، معماری **Dual-Cylinder** با جداسازی preference از dispreference، سه سطح abstraction و retirement در اثر تناقض، سهمی متمایز دارد. مرورها نشان می‌دهند memory drift و error compounding جدی‌اند: preference انتزاعیِ نادرست اگر زود ثبت شود، profile بعدی را منحرف می‌کند. در نتیجه، retirement انتخابی و صریح مزیت دارد؛ هرچند باید با temporal validity، confidence، provenance و context-dependence تکمیل شود، زیرا هر تناقضی به‌معنای منسوخ‌شدن نیست.

## ۶. ارکستراسیون چندعاملیِ LLM

سامانه‌های چندعاملی از گفت‌وگوی آزاد agent-to-agent در AutoGen و ChatDev، به workflowهای ساخت‌یافته، state machine و routing مبتنی بر graph مانند LangGraph و MetaGPT نزدیک شده‌اند. **AutoGen** الگوی conversation-driven را رایج کرد؛ **MetaGPT** با SOP و artifact ساخت‌یافته، بداهه‌گویی را محدود کرد؛ و LangGraph مبنای عملیِ orchestration stateful در معماری هدف است.

کارهای جدید بر error cascade، non-termination، latency و correlated error میان عامل‌های مشابه تأکید دارند. **From Spark to Fire** نشان می‌دهد خطاهای کوچک بنا بر communication topology می‌توانند به false consensus تبدیل شوند و پژوهش‌های scaling نیز افزایش تعداد عامل‌ها را تضمین بهبود نمی‌دانند. پس routing قطعیِ hub-and-spoke با مسئولیت‌های محدود برای Dialog، Memory، Revisor و Researcher، هم‌راستا با اجماع reliability-first است. بهای آن، hub fragility، serialization overhead و هزینهٔ token/latency است؛ این موارد باید به‌صورت per-agent call count، latency سرتاسری و تعداد refinement loop گزارش شوند.

## ۷. KG خودبه‌روز و در حال گسترش

KGهای ایستا برای حوزه‌های علمیِ پرتحول به‌سرعت کهنه می‌شوند. سامانه‌های پویا در زمان اجرا از APIهای بیرونی مانند OpenAlex داده می‌گیرند، tripleهای جدید می‌سازند، nodeها را embed می‌کنند و نمایهٔ پایدار را به‌روزرسانی می‌کنند. **Tree-KG** ساخت domain KG قابل‌گسترش را مطرح می‌کند؛ **Graphiti/Zep** به‌روزرسانی temporal پیوسته را نشان می‌دهد؛ **KARMA** enrichment چندعاملی با schema alignment و conflict resolution عرضه می‌کند؛ **AutoSchemaKG** schema را از داده القا می‌کند؛ و **ATOM** بر ساخت incremental temporal KG و semantic drift تمرکز دارد.

مسئلهٔ بنیادی، governance در طول زمان است: آیا node تازه واقعاً موجودیت جدیدی است؟ تعارض‌ها چگونه حل شوند؟ versionهای تاریخی چگونه حفظ شوند؟ و چگونه از ontology proliferation یا relation hallucinated جلوگیری شود؟ برای گراف علمی مبتنی بر OpenAlex، canonical ID باید پایهٔ deduplication باشد و schema fixed/validated همراه با live-schema injection، خطر schema drift را کاهش دهد. گسترش از منبع ساخت‌یافته و trusted نسبت به evolution خودمختارِ وب باز، مسئله‌ای کنترل‌شده‌تر اما همچنان نیازمند provenance و rollback است.

## ۸. توصیه‌گر علمی گفت‌وگومحور

Conversational Recommender Systemها از slot filling و keyword profile به profileسازی معنایی، clarification فعال و مدیریت تضاد ترجیحات حرکت کرده‌اند. **SurveyAgent** دانش مقاله، recommendation و QA را در رابط گفت‌وگویی گرد می‌آورد؛ **Scholar Inbox** از ratingهای مثبت/منفی، active learning و ingest پیوستهٔ مقاله‌های جدید استفاده می‌کند؛ **PURE** like/dislike و تعارض profile را مدیریت می‌کند؛ **SciNUP** profile علاقهٔ علمی به زبان طبیعی را benchmark می‌کند؛ و **PaperFlow** adaptation طولی به جریان روزانهٔ مقاله را مدل می‌کند.

نوآوری قابل‌دفاع معماری هدف نه در «توصیهٔ مقاله با LLM» به‌تنهایی، بلکه در ترکیب profileسازی گفت‌وگویی و چندنوبتی، حافظهٔ پایدار آگاه از تناقض، retrieval مبتنی بر KG، Revisor برای کنترل faithfulness/coverage و امکان تحقیق/گسترش گراف هنگام ناکفایتی شواهد است. چالش‌ها user fatigue در اثر clarification بیش از حد، sycophancy مدل، cold start و خطر پیشنهاد مقالهٔ خارج از candidate set هستند.

## ۹. روش‌شناسی ارزیابی

معیارهای QA سنتی مانند Exact Match و F1 برای agentهای چندمرحله‌ای، profile building، constraint satisfaction و faithfulness کافی نیستند. **RAGAS** معیارهای faithfulness، answer relevance، context precision و context recall را بدون مرجع استاندارد کرده است؛ **ARES** با synthetic query و judgeهای آموزش‌دیده، فاصلهٔ retrieval و generation را تحلیل می‌کند؛ **MuSiQue** و **WebQuestionsSP/ComplexWebQuestions** معیارهای مرسوم multi-hop KGQAاند؛ و benchmarkهای جدید مانند MultiHop-RAG، GRBENCH، GraphRAG-Bench و RAGSearch، evidence، graph construction، reasoning و budget هم‌ارز را می‌سنجند.

ارزیابی مطلوب چهار بُعد دارد: (۱) درستی plan و retrieval، (۲) grounding و faithfulness generation، (۳) موفقیت سرتاسریِ توصیه یا QA، و (۴) efficiency/robustness شامل latency، token، cost، پایداری، failure rate و offline graph-build cost. harness گفت‌وگویی چندقیدی برای رفتار یکپارچه لازم است، اما باید در کنار benchmark استاندارد چندپرشی، ranking آفلاین توصیه و گزارش RAGAS/ARES ارائه شود. LLM-as-a-Judge نیز ground truth نیست و باید با human inspection یا evidence-based metricهای قطعی کالیبره شود.

## ۱۰. سنتز و جایگاه معماری

چهار گذار معماری، فناوری روز را توصیف می‌کنند:

1. **از generation نامقید به determinism نوروسمبولیک:** LLM plan یا tool call می‌سازد، اما لایهٔ ثابت و اعتبارسنجی‌شده اجرا می‌کند.
2. **از corpus ایستا به گسترش گراف در زمان پرس‌وجو:** عامل‌ها دادهٔ خارجی دریافت می‌کنند، node جدید می‌نویسند و index پایدار را بدون downtime به‌روز می‌کنند.
3. **از context buffer تخت به lifecycle چندلایهٔ حافظه:** preference و negative constraint جدا می‌شوند و update/delete با triggerهای semantic اجرا می‌شوند.
4. **از dense vector عمومی به adapter چندوجهی:** بازنمایی مقاله بر اساس نوع عملیات پایین‌دست، مانند similarity، classification یا graph matching، تخصصی می‌شود.

قوی‌ترین جایگاه پایان‌نامه، «یکپارچه‌سازیِ reliability-first» است. pipeline پنج‌مرحله‌ای HDQA با typed-DAG، live schema و primitiveهای deterministic؛ حافظهٔ Dual-Cylinder با سه سطح abstraction و contradiction-triggered retirement؛ و حلقهٔ Researcher/Revisor برای گسترش KG و اصلاح توصیه، ترکیبی منسجم می‌سازند. محدودیت‌های مهم نیز باید صریح باشند: خطر over-pruning شواهد واسط، entity resolution در KG پویا و لزوم benchmark استانداردِ retrieval core در کنار harness سفارشی.
