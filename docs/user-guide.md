# User guide

## Sign in and select data

Precondition: An operator has started the application and configured an account.

1. Open the application URL supplied by the operator.
2. Enter the configured email address and password.
3. Submit the login form.
4. Open the dataset library.
5. Upload a CSV file with a title.
6. Open the saved dataset.
7. Inspect the row preview and original column names.

Expected result: The dataset remains available after a page reload.
The preview displays source values as strings.
It does not infer scientific meanings or change the CSV.

Default intake limits are 10 MiB, 100,000 data rows, and 200 columns.
Headers must be nonempty and unique.
The file must contain at least one data row.

If upload fails, correct the reported input error.
If the result is uncertain after a reload, inspect the dataset list before you upload again.

Use **Data**, **Context**, and **Chat** in the workspace navigation to move between views.
An open conversation also has an **Analysis** view.
Open **Dataset library** in the header to search or page through your datasets on any screen.

## Prepare and review context

Precondition: A saved dataset is open.

1. Select **Context** in the workspace navigation.
2. Add a text source, Markdown source, or pasted note.
3. Select the sources for preparation.
4. Start preparation.
5. Open the resulting draft revision.
6. Inspect the dataset statements and each relevant column.
7. Open citations to inspect their exact source passages.
8. Review, correct, withdraw, or mark statements unresolved.
9. Save a draft or reviewed revision.

Expected result: History contains a new immutable revision.
The earlier revision remains available.

Review means that a review action was recorded.
It does not mean that all statements are known or scientifically established.
The participant map shows shared relationship membership.
It is not the analysis causal graph.

If preparation fails, inspect its saved error and attempt count.
Use retry only when the application permits recovery.
A changed source or exhausted preparation needs a separate preparation.

## Discuss and explore

Precondition: A dataset or saved context revision is open.

1. Select **Chat** in the workspace navigation, or **Open chat with this context** from a saved revision.
2. Create a conversation.
3. Enter a question.
4. Press Enter to send the message.

Use Shift+Enter to add a newline.
An active input-method composition does not submit the message.

Expected result: The saved turn shows its status and then a complete reply or visible failure.
The conversation retains its exact input references.

Chat uses the full workspace width.
Switch between **Chat** and **Analysis** without losing an unsent message.
After **Inspect selected context**, use **Back to conversation** to return to the same saved chat.

For a chart or numerical exploration, request the computation explicitly.
Inspect the resulting code, method, figure, and limitations.
Use **Use in follow-up** to select a saved exploratory artifact for the next turn.

Exploration can inspect the dataset before analysis.
Treat any comparisons you have already inspected as prior information when interpreting the result.

## Apply a causal question

Start from a saved Context revision. Initial extraction gives you proposed statements with citations. Review the relevant statements against their sources to save a curated revision.

1. Select **Update context** in Chat.
2. Ask to finalize your exact causal question using the reviewed facts. If a material detail is missing, discuss the smallest correction needed.
3. Inspect the outcome, exposure, and supporting source links in the proposal. A documented policy event can serve as the exposure when the table has no exposure flag.
4. Select **Apply changes** and open **Analysis** to review the applied question and Context Pack.

Apply saves the question, its evidence, any submitted edits, and the Chat selection together. Earlier turns and Runs keep their exact inputs.

## Start and inspect analysis

1. Select **Analysis** in the workspace navigation and confirm the applied question and dataset version.
2. Check the [live execution setting](operations.md#configuration-reference) before selecting **Start Analysis**. A live run can execute after verification without a second prompt. The Run opens with its original question, dataset version, and Context Pack pinned.
3. Open **Policy** to inspect the reviewed Design, including its effects, assumptions, methods, and checks.
4. Open **Coding** to follow generated implementation and independent synthetic verification. A blocked verification displays the reason and withholds a live result.
5. For a Run with live execution enabled, open the saved verified result in Chat from its Run inspector. Ask follow-up questions about the same saved artifact.

The [Experiment Policy handoff](experiment-design-handoff.md) explains the Design and Coding contract.

## Inspect and discuss results

When a run publishes a result, select **Open verified result in Chat**. Check its version, methods, values and limitations before asking a follow-up question. The saved reply cites the supporting run. A new result can inform future messages. It cannot supply evidence to a turn that was already submitted.

## Resume after an interruption

Reopen the dataset and its saved conversation. Select **Analysis** and choose the run under **Saved Runs**. Use **Events** to inspect progress. A disconnected browser leaves the worker running. Starting another run creates a separate record. If execution is blocked, inspect the recorded reason before deciding whether to revise the study or start again.
