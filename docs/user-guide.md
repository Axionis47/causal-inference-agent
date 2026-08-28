# User guide

## Sign in and select data

Precondition: An operator has started the application and configured an account.

1. Open the application URL supplied by the operator.
2. Enter the configured email address and password.
3. Submit the login form.
4. Open the dataset library.
5. Choose **Upload CSV**. Type a short title or choose a file first to get an editable name suggestion.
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
The header shows **Dataset library** followed by the name of the open dataset.
Select **Dataset library** to return to the list and search by saved title.
Names omit UUIDs and long hexadecimal hashes. Open **Source identity** on the Data tab
to see the original filename, any unabridged title, IDs, and checksum.

## Prepare and review context

Precondition: A saved dataset is open.

1. Select **Context** in the workspace navigation.
2. Add a text source, Markdown source, or pasted note.
3. Select the sources for preparation.
4. Start preparation.
5. Open the resulting draft revision.
6. Inspect the dataset statements and each relevant column. The heading shows review counts. Open any field marked **Not supplied** to see which details are missing.
7. Open citations to inspect their exact source passages.
8. Review, correct, withdraw, or mark statements unresolved. Switch sections to compare the staged changes. Use **Undo change** on a statement to restore its saved version.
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
2. Give the conversation a title. Check **Context revision** or choose **Dataset only** and select **Create conversation**.
3. Enter a question.
4. Press Enter to send the message.

Use Shift+Enter to add a newline.
An active input-method composition does not submit the message.

Expected result: The saved turn shows its status and then a complete reply or visible failure.
The conversation retains its exact input references.

Select **Context Pack** to inspect the dataset statements, columns and cited sources beside the conversation. On narrow screens the panel opens above the messages. Select the button again to hide it.
While a reply is pending, the thinking indicator follows the worker's saved activity. You can continue drafting your next message.
Visit **Data**, **Context** or **Analysis** and return to the same chat to resume your draft with its message mode and attachments. Reloading the page or signing out clears the draft.
After **Inspect selected context**, use **Back to conversation** to return to the same saved chat.

For a chart or numerical exploration, request the computation explicitly.
Inspect the resulting code, method, figure, and limitations.
Select **Use in follow-up** on a chart or table to attach it to your next message.

### Find a saved artifact

1. Open **Artifact library** beside the message box in the conversation that produced the artifact.
2. Search by a word in the original request, chart summary, filename or analysis question. Use **Preview** to inspect a match.
3. Select **Attach** for up to four items. Choose **Done** and check the names beside your draft. You can remove any item before sending.

Each selection applies to one message. To refer to the same saved evidence later, attach it again. A message with no attachments can still discuss the dataset, applied context and earlier conversation.

Exploration can inspect the dataset before analysis.
Treat any comparisons you have already inspected as prior information when interpreting the result.

## Apply a causal question

Start a conversation with a saved Context Pack. Review the relevant statements and citations before analysis. For studies with year or month labels, [Study timing](context-slice.md#reviewed-timing) lets you authorize bounded checks of pre-treatment history.

1. Select **Set analysis question**. Enter the comparison, population, outcome and time period you care about.
2. Select **Apply question**. Check the displayed question and revision. This saves the request without starting an analysis.
3. To study another effect on the same evidence, select **Edit question**. Earlier runs keep their original inputs and results.

To discuss a question first, use **Update context**. Review the proposed question and any factual changes before selecting **Apply changes**. A question alone reuses the current pack. A factual edit saves a new revision. Chat keeps the question text and resolves references supplied by that proposal against the new revision. An earlier proposal may need a fresh discussion if its inputs changed.

## Start and inspect analysis

1. In **Chat**, check the question, dataset version and context revision. If the chat has no question, select **Set analysis question** to enter one. A dataset-only conversation needs a new chat with a saved Context Pack.
2. Select **Start Analysis**. When [live execution](operations.md#configuration-reference) is enabled, the button includes a notice that verified code can run on the selected data without a second prompt.
3. **Run progress** opens beside the conversation. Expand **Design** to follow evidence review, proposals, objections and acceptance. **Coding** opens when the worker starts that stage. Its timeline includes synthetic checks and repairs. A blocker appears with its reason. You can keep chatting or inspect the Context Pack while the run continues.
4. Select **Inspect run** to see the frozen Context Pack, reviewed policy, generated implementation, verification checks and full event history. In **Policy**, expand **Cohort and Evidence** and select a column description to inspect its exact saved identity. **Analysis** lists the conversation's saved runs.
5. Open a published result in Chat to discuss it. After a run ends, **Run again** starts a separate run using the same applied inputs. Applying a different question or context revision makes **Start Analysis** available for the new inputs.

The [Experiment Policy handoff](experiment-design-handoff.md) explains the Design and Coding contract.

## Inspect and discuss results

When a run publishes a result, select **Open verified result in Chat**. Check its version, methods, values and limitations. Look for **Withheld** entries. These list the affected results and failed checks. A missing result carries no numerical value. Select **Use in follow-up** before asking about its findings. The saved reply can cite the supporting run. A new result can inform future messages. It cannot supply evidence to a turn that was already submitted.

## Resume after an interruption

Reopen the dataset and its saved conversation. **Run progress** shows the selected run or the latest run for that conversation. **Context Pack** shows the conversation's current revision, which can differ from the run's frozen revision. To inspect a different run, select **Analysis** and expand the saved runs list. **Events** shows the full journal.

If the connection drops, the worker continues. Reconnect to see the latest saved step. Starting another run creates a separate record. If execution is blocked, inspect the recorded reason before deciding whether to revise the study or start again.
