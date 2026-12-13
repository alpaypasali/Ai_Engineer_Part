"""ClauseFinder TR — local, stateless RAG chatbot."""
import gradio as gr
from src.rag_pipeline import load_rag_pipeline, answer_question


def format_chat_response(final_response):
    status = final_response["status"]

    if status == "ANSWERED":
        sections = [
            "### Cevap",
            final_response["answer"],
            "### Kaynaklar",
        ]
        for citation in final_response["citations"]:
            sections.append(
                f"**[{citation['source_id']}] {citation['document_name']}**\n\n"
                f"**Corpus ID:** `{citation['parent_corpus_id']}`\n\n"
                f"**Chunk ID:** `{citation['chunk_id']}`\n\n"
                f"**Alıntı:** {citation['quote']}"
            )
        sections.append(
            "*Not: Bu cevap mevcut bilgi tabanındaki sözleşme parçalarına "
            "dayanmaktadır. Kaynak ve alıntı doğrulaması, cevabın anlamsal "
            "doğruluğunu garanti etmez. Hukuki danışmanlık değildir.*"
        )
        return "\n\n".join(sections)

    messages = {
        "INSUFFICIENT_EVIDENCE": (
            "### Yeterli bilgi bulunamadı\n\n"
            "Getirilen sözleşme parçalarında sorunuzu güvenilir şekilde "
            "cevaplamak için yeterli kanıt bulunmamaktadır."
        ),
        "UNVERIFIED_ANSWER": (
            "### Cevap doğrulanamadı\n\n"
            "Güvenilir kaynak doğrulaması yapılamadığı için cevap gösterilmemektedir."
        ),
        "INVALID_OUTPUT": (
            "### Cevap işlenemedi\n\n"
            "Model çıktısı geçerli cevap formatına uygun değildir."
        ),
        "INVALID_INPUT": (
            "### Geçersiz soru\n\n"
            "Lütfen geçerli bir sözleşme sorusu girin."
        ),
    }
    return messages[status]


def chat_callback(message, history):
    # History is deliberately not passed to the RAG pipeline.
    result = answer_question(message)
    return format_chat_response(result["final_response"])


def submit_message(message, history):
    response = chat_callback(message, history)
    history = list(history or [])
    history.append({"role": "user", "content": message or ""})
    history.append({"role": "assistant", "content": response})
    return history, ""


with gr.Blocks(title="ClauseFinder TR") as demo:
    gr.Markdown(
        "# ClauseFinder TR\n"
        "### Türkçe Sözleşme Bilgi Asistanı\n\n"
        "Türkçe sözleşme sorularınızı kaynaklarıyla yanıtlayan eğitim amaçlı "
        "bir RAG prototipidir. Yanıtlar hatalı veya eksik olabilir; "
        "hukuki danışmanlık amacı taşımaz.\n\n"
        "**Kullanım açıklaması:** ClauseFinder her soruyu bağımsız olarak "
        "değerlendirir. Sorunuzda sözleşme türünü, ilgili hükmü ve öğrenmek "
        "istediğiniz bilgiyi açıkça belirtin. Önceki konuşmalar model "
        "tarafından kullanılmaz.\n\n"
        "**Örnek sorular:**\n\n"
        "- Faturaya yazılı itiraz süresi ne kadardır?\n"
        "- Hasılat Paylaşım Sözleşmesinde yatırımın finansmanından "
        "hangi taraf sorumludur?\n"
        "- Banka Hesap Rehni Sözleşmesinde tebligata ilişkin "
        "hangi hükümler bulunmaktadır?"
    )
    chatbot = gr.Chatbot(label="Sohbet", height=500)
    with gr.Row():
        question = gr.Textbox(
            placeholder="Sözleşme sorunuzu yazın...",
            label="Sorunuz",
            lines=1,
            scale=5,
        )
        send = gr.Button("Gönder", variant="primary", scale=1)
        clear = gr.ClearButton([question, chatbot], value="Temizle")

    send.click(submit_message, [question, chatbot], [chatbot, question])
    question.submit(submit_message, [question, chatbot], [chatbot, question])


if __name__ == "__main__":
    load_rag_pipeline()
    demo.launch(server_name="127.0.0.1", share=False)
