from data_loader import DataLoader
from embedding_creator import EmbeddingCreator
from rag_analyzer import RAGAnalyzer

def main():
    print("\n" + "="*70)
    print("🚀 RAG-BASED FRAUD DETECTION SYSTEM")
    print("="*70)

    # Step 1: Load data
    print("\n📂 STEP 1: Loading transaction data...")
    loader = DataLoader(data_folder='data')
    user_profiles = loader.load_all_csv_files()

    if not user_profiles:
        print("❌ No data loaded! Please add CSV files to the 'data' folder")
        return

    # Step 2: Initialize embedding creator in on-demand mode
    print("\n🔧 STEP 2: Creating embeddings (on-demand mode)...")
    creator = EmbeddingCreator(on_demand=True)

    # Step 3: Initialize RAG analyzer
    print("\n🤖 STEP 3: Initializing RAG analyzer...")
    analyzer = RAGAnalyzer(loader, creator)

    # Get a sample user for testing
    first_user_df = list(user_profiles.values())[0]
    sample_cc = first_user_df['cc_num'].iloc[0]
    sample_user = first_user_df['first'].iloc[0]

    print(f"\n🎯 Testing with user: {sample_user}")
    print(f"💳 Credit card: {sample_cc}")

    # Example test: normal transaction (on-demand)
    print("\n" + "="*70)
    print("🧪 RUNNING AUTOMATED TESTS (On-Demand)")
    print("="*70)

    print("\n\n🧪 TEST 1: Normal grocery purchase")
    analysis1 = analyzer.analyze_transaction(
        cc_num=sample_cc,
        merchant='Walmart',
        category='grocery_pos',
        amount=50.00
    )
    analyzer.print_analysis_report(analysis1)

    # ... your other tests remain the same ...

    # Interactive mode
    print("\n" + "="*70)
    print("🎮 INTERACTIVE MODE")
    print("="*70)
    print("You can now test your own transactions!")
    print("Type 'quit' to exit\n")

    while True:
        print("-"*70)
        merchant = input("Enter merchant name (or 'quit'): ").strip()
        if merchant.lower() == 'quit':
            break

        category = input("Enter category: ").strip()
        amount_str = input("Enter amount ($): ").strip()

        try:
            amount = float(amount_str)
            analysis = analyzer.analyze_transaction(
                cc_num=sample_cc,
                merchant=merchant,
                category=category,
                amount=amount
            )
            analyzer.print_analysis_report(analysis)
        except ValueError:
            print("❌ Invalid amount! Please enter a number.")
        except Exception as e:
            print(f"❌ Error: {e}")

    print("\n👋 Thank you for using the RAG Fraud Detection System!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
