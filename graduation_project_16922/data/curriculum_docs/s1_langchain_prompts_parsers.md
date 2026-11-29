# Sprint 1 - Prompt templates, Pydantic schemas and output parsers

A prompt template separates the fixed instructions of an application from the variables that change on every call. With ChatPromptTemplate the system message states the role and the output contract, and the human message carries the student's code or question. Because the template is a Runnable, it composes with a model and a parser using the pipe operator: prompt, then model, then parser. This is LangChain Expression Language, usually shortened to LCEL.

Free text is hard to automate, so graders must return structure. Pydantic lets you declare the shape once: a verdict class with a score between 0 and 100, a list of feedback points and a pass status. A PydanticOutputParser generates format instructions that are injected into the prompt and then validates the model reply. If the reply does not fit the schema the parser raises a validation error, which the application can catch and retry instead of passing malformed data downstream.

Good schema design keeps fields small and typed. Use constrained numbers for scores, a literal type for pass or fail, and a minimum length for the feedback list so an empty review is rejected. Add field descriptions because they are copied into the format instructions and steer the model.
