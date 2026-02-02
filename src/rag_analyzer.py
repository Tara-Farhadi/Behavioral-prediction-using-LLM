"""
FILE 3: RAG ANALYZER (On-Demand Version)
Purpose: Analyze transactions and create embeddings only when needed
"""

from typing import Dict
from datetime import datetime


class RAGAnalyzer:
    """Uses RAG with on-demand embedding creation"""
    
    def __init__(self, data_loader, embedding_creator):
        """Initialize the RAG analyzer"""
        self.data_loader = data_loader
        self.embedding_creator = embedding_creator
        print("✅ RAG Analyzer ready (On-Demand Mode)!\n")
    
    def analyze_transaction(self,
                           cc_num: str,
                           merchant: str,
                           category: str,
                           amount: float,
                           trans_date_trans_time: str = None) -> Dict:
        """
        Analyze a transaction using RAG
        Embeddings are created on-demand only for this user
        """
        if trans_date_trans_time is None:
            trans_date_trans_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        print("\n" + "="*70)
        print("🔍 ANALYZING NEW TRANSACTION")
        print("="*70)
        print(f"💳 Card: {cc_num}")
        print(f"🏪 Merchant: {merchant}")
        print(f"📦 Category: {category}")
        print(f"💰 Amount: ${amount:.2f}")
        print(f"📅 Date: {trans_date_trans_time}")
        print("="*70)
        
        # Step 1: Get user data
        print("\n📊 Step 1: Loading user profile...")
        user_stats = self.data_loader.get_user_statistics(cc_num)
        
        if user_stats is None:
            return {
                'status': '❓ UNKNOWN USER',
                'risk_score': 0.5,
                'message': 'No historical data found for this credit card',
                'risk_factors': ['No previous transactions on record']
            }
        
        print(f"   ✅ Found user: {user_stats['user_name']}")
        print(f"   ✅ Historical transactions: {user_stats['total_transactions']}")
        
        # Step 2: Create embeddings ONLY for this user (if not already done)
        print("\n🔧 Step 2: Preparing embeddings for this user...")
        user_df = self.data_loader.get_user_by_cc_number(cc_num)
        self.embedding_creator.embed_user_if_needed(
            cc_num=str(cc_num),
            user_name=user_stats['user_name'],
            df=user_df
        )
        
        # Step 3: RAG - Search for similar transactions
        print("\n🔎 Step 3: Searching for similar transactions (RAG)...")
        query_text = (
            f"Purchase at {merchant} in category {category} "
            f"for ${amount:.2f}"
        )
        
        similar_transactions = self.embedding_creator.search_similar_transactions(
            query_text=query_text,
            cc_num=cc_num,
            n_results=10
        )
        
        num_similar = len(similar_transactions['documents'][0]) if similar_transactions['documents'][0] else 0
        print(f"   ✅ Found {num_similar} similar transactions")
        
        # Step 4: Analyze and calculate risk
        print("\n🧮 Step 4: Analyzing patterns and calculating risk...")
        analysis = self._calculate_risk(
            user_stats=user_stats,
            similar_transactions=similar_transactions,
            merchant=merchant,
            category=category,
            amount=amount
        )
        
        # Show embedding stats
        stats = self.embedding_creator.get_stats()
        print(f"\n📊 Embedding Stats: {stats['users_embedded']} users cached, "
              f"{stats['total_embeddings']} total embeddings")
        
        return analysis
    
    def _calculate_risk(self,
                       user_stats: Dict,
                       similar_transactions: Dict,
                       merchant: str,
                       category: str,
                       amount: float) -> Dict:
        """Calculate risk score based on patterns"""
        
        risk_factors = []
        risk_score = 0.0
        
        # Analysis 1: Category frequency
        common_categories = user_stats['common_categories']
        total_trans = user_stats['total_transactions']
        category_count = common_categories.get(category, 0)
        category_ratio = category_count / total_trans
        
        if category_ratio == 0:
            risk_factors.append(
                f"🚨 Brand new category: '{category}' (never used before)"
            )
            risk_score += 0.30
        elif category_ratio < 0.1:
            risk_factors.append(
                f"⚠️  Rare category: '{category}' (only {category_ratio*100:.1f}% of history)"
            )
            risk_score += 0.20
        else:
            risk_factors.append(
                f"✅ Normal category: '{category}' ({category_ratio*100:.1f}% of history)"
            )
        
        # Analysis 2: Merchant familiarity
        common_merchants = user_stats['common_merchants']
        merchant_count = common_merchants.get(merchant, 0)
        
        if merchant_count == 0:
            risk_factors.append(
                f"⚠️  New merchant: '{merchant}' (first time)"
            )
            risk_score += 0.15
        else:
            risk_factors.append(
                f"✅ Known merchant: '{merchant}' (used {merchant_count} times)"
            )
        
        # Analysis 3: Amount analysis
        avg_amount = user_stats['avg_amount']
        std_amount = user_stats['std_amount']
        max_amount = user_stats['max_amount']
        
        if std_amount > 0:
            z_score = abs((amount - avg_amount) / std_amount)
        else:
            z_score = 0
        
        if amount > max_amount * 2:
            risk_factors.append(
                f"🚨 Extremely high: ${amount:.2f} (2x previous max of ${max_amount:.2f})"
            )
            risk_score += 0.40
        elif amount > max_amount * 1.5:
            risk_factors.append(
                f"⚠️  Very high amount: ${amount:.2f} (max before: ${max_amount:.2f})"
            )
            risk_score += 0.30
        elif z_score > 2:
            risk_factors.append(
                f"⚠️  Unusual amount: ${amount:.2f} (avg: ${avg_amount:.2f})"
            )
            risk_score += 0.25
        else:
            risk_factors.append(
                f"✅ Normal amount: ${amount:.2f} (avg: ${avg_amount:.2f})"
            )
        
        # Analysis 4: Similarity to past transactions
        if similar_transactions['documents'][0]:
            distances = similar_transactions['distances'][0]
            
            if len(distances) > 0:
                avg_distance = sum(distances) / len(distances)
                
                if avg_distance > 0.6:
                    risk_factors.append(
                        f"⚠️  Low similarity to past behavior"
                    )
                    risk_score += 0.15
                else:
                    risk_factors.append(
                        f"✅ Similar to past transactions"
                    )
        
        # Normalize
        risk_score = min(1.0, risk_score)
        
        # Determine status
        if risk_score < 0.3:
            status = '🟢 LOW RISK'
            message = 'Transaction matches normal user behavior'
        elif risk_score < 0.6:
            status = '🟡 MEDIUM RISK'
            message = 'Some unusual patterns - review recommended'
        else:
            status = '🔴 HIGH RISK'
            message = 'Highly suspicious - verification required!'
        
        return {
            'status': status,
            'risk_score': round(risk_score, 3),
            'message': message,
            'risk_factors': risk_factors,
            'user_stats': {
                'name': user_stats['user_name'],
                'avg_amount': round(avg_amount, 2),
                'total_transactions': total_trans,
                'top_categories': dict(list(common_categories.items())[:3]),
                'top_merchants': dict(list(common_merchants.items())[:3])
            }
        }
    
    def print_analysis_report(self, analysis: Dict):
        """Print analysis nicely"""
        print("\n" + "="*70)
        print("📋 FRAUD DETECTION REPORT")
        print("="*70)
        
        print(f"\n{analysis['status']}")
        print(f"⚡ Risk Score: {analysis['risk_score']:.3f} / 1.000")
        print(f"\n💬 {analysis['message']}")
        
        print("\n🔍 Analysis Details:")
        for factor in analysis['risk_factors']:
            print(f"   {factor}")
        
        if 'user_stats' in analysis:
            stats = analysis['user_stats']
            print(f"\n👤 User Profile Summary:")
            print(f"   Name: {stats['name']}")
            print(f"   Avg Amount: ${stats['avg_amount']:.2f}")
            print(f"   Total Transactions: {stats['total_transactions']}")
            print(f"   Top Categories: {list(stats['top_categories'].keys())}")
            print(f"   Top Merchants: {list(stats['top_merchants'].keys())}")
        
        print("="*70 + "\n")