from langchain_community.llms import Ollama
#print("Ollama imported successfully")

from langchain_community.document_loaders import PyPDFLoader
#print("PyPDFLoader imported successfully")

from langchain_community.embeddings import OllamaEmbeddings
#print("OllamaEmbeddings imported successfully")

from langchain_community.vectorstores import Chroma
#print("Chroma imported successfully")

from langchain.text_splitter import CharacterTextSplitter
#print("CharacterTextSplitter imported successfully")

from langchain.chains import RetrievalQA
#print("RetrievalQA imported successfully")


print("All modules imported successfully")

# Path to your PDF file
pdf_path = r"C:/Users/preyn/OneDrive/Desktop/tcodeslist.pdf"

try:
    print("Loading PDF...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print("PDF loaded successfully")

    print("Processing document...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    print("Document processing complete")

    print("Creating embeddings...")
    embeddings = OllamaEmbeddings(model="llama3")
    print("Embeddings created")

    print("Creating vector store...")
    db = Chroma.from_documents(texts, embeddings)
    print("Vector store created")

    print("Setting up QA system...")
    retriever = db.as_retriever()
    llm = Ollama(model="llama3")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    print("QA system is ready")

    def query_tcode(query):
        result = qa_chain({"query": query})
        return result["result"]

    print("Testing with a sample query...")
    print(query_tcode("What is a T-code related to stock overview?"))

except Exception as e:
    print(f"An error occurred: {str(e)}")

print("Script execution complete")