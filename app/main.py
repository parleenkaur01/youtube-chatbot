from dotenv import load_dotenv
from embeddings import create_retriever
from chatbot import create_chain

def main():
    load_dotenv()

    video_id = "0-LAT4HjWPo"

    try:
        print("Initializing retriever...")
        retriever = create_retriever(video_id)

        if not retriever:
            print("Failed to create retriever")
            return

        print("Creating chain...")
        chain = create_chain(retriever)

        if not chain:
            print("Failed to create chain")
            return

        print("\n✅ Chatbot ready! Type 'exit' to quit.\n")

        while True:
            try:
                query = input("Ask: ")

                if query.lower() == "exit":
                    print("Goodbye!")
                    break

                response = chain.invoke(query)

                print("\nAnswer:", response)

            except KeyboardInterrupt:
                print("\nExiting...")
                break

            except Exception as e:
                print(f"Error during query: {e}")

    except Exception as e:
        print(f"Initialization error: {e}")


if __name__ == "__main__":
    main()