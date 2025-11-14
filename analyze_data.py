import httpx
import asyncio
from collections import Counter, defaultdict
from datetime import datetime
import json

AURORA_API_URL = "https://november7-730026606190.europe-west1.run.app"

async def fetch_all_messages():
    """Fetch all messages from Aurora API"""
    all_messages = []
    skip = 0
    limit = 100
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        while True:
            try:
                response = await client.get(
                    f"{AURORA_API_URL}/messages/",
                    params={"skip": skip, "limit": limit}
                )
                response.raise_for_status()
                data = response.json()
                
                items = data.get("items", [])
                if not items:
                    break
                
                all_messages.extend(items)
                print(f"Fetched {len(items)} messages (total: {len(all_messages)})")
                
                if len(all_messages) >= data.get("total", 0):
                    break
                
                skip += limit
                
            except Exception as e:
                print(f"Error: {e}")
                break
    
    return all_messages

def analyze_messages(messages):
    """Analyze messages for anomalies and patterns"""
    
    print("\n" + "=" * 70)
    print("AURORA DATA ANALYSIS - ANOMALIES AND INCONSISTENCIES")
    print("=" * 70)
    
    # Basic statistics
    print(f"\n📊 BASIC STATISTICS")
    print(f"Total messages: {len(messages)}")
    print(f"Unique users: {len(set(m['user_id'] for m in messages))}")
    print(f"Unique user names: {len(set(m['user_name'] for m in messages))}")
    
    # Message length analysis
    print(f"\n📏 MESSAGE LENGTH ANALYSIS")
    lengths = [len(m['message']) for m in messages]
    print(f"Average length: {sum(lengths) / len(lengths):.1f} characters")
    print(f"Shortest: {min(lengths)} characters")
    print(f"Longest: {max(lengths)} characters")
    
    # Find unusually short messages
    short_messages = [m for m in messages if len(m['message']) < 10]
    if short_messages:
        print(f"\n⚠️  Found {len(short_messages)} unusually short messages (< 10 chars)")
        for msg in short_messages[:3]:
            print(f"   - '{msg['message']}' from {msg['user_name']}")
    
    # Find unusually long messages
    long_messages = [m for m in messages if len(m['message']) > 500]
    if long_messages:
        print(f"\n⚠️  Found {len(long_messages)} unusually long messages (> 500 chars)")
    
    # User activity analysis
    print(f"\n👤 USER ACTIVITY ANALYSIS")
    user_message_counts = Counter(m['user_name'] for m in messages)
    most_active = user_message_counts.most_common(5)
    print(f"Most active users:")
    for user, count in most_active:
        print(f"   - {user}: {count} messages")
    
    # Single-message users
    single_message_users = [user for user, count in user_message_counts.items() if count == 1]
    print(f"\nUsers with only 1 message: {len(single_message_users)}")
    
    # Name inconsistencies
    print(f"\n🔤 NAME CONSISTENCY CHECK")
    user_id_to_names = defaultdict(set)
    for m in messages:
        user_id_to_names[m['user_id']].add(m['user_name'])
    
    inconsistent_users = {uid: names for uid, names in user_id_to_names.items() if len(names) > 1}
    if inconsistent_users:
        print(f"⚠️  Found {len(inconsistent_users)} users with multiple name variations:")
        for uid, names in list(inconsistent_users.items())[:5]:
            print(f"   - User {uid}: {', '.join(names)}")
    else:
        print("✓ No name inconsistencies found")
    
    # Timestamp analysis
    print(f"\n⏰ TIMESTAMP ANALYSIS")
    try:
        timestamps = []
        for m in messages:
            try:
                # Try parsing timestamp (adjust format as needed)
                ts = datetime.fromisoformat(m['timestamp'].replace('Z', '+00:00'))
                timestamps.append(ts)
            except:
                pass
        
        if timestamps:
            print(f"Earliest message: {min(timestamps)}")
            print(f"Latest message: {max(timestamps)}")
            
            # Check for future timestamps
            now = datetime.now()
            future_messages = [ts for ts in timestamps if ts > now]
            if future_messages:
                print(f"⚠️  Found {len(future_messages)} messages with future timestamps")
    except Exception as e:
        print(f"Could not analyze timestamps: {e}")
    
    # Content pattern analysis
    print(f"\n🔍 CONTENT PATTERN ANALYSIS")
    
    # Empty or whitespace-only messages
    empty_messages = [m for m in messages if not m['message'].strip()]
    if empty_messages:
        print(f"⚠️  Found {len(empty_messages)} empty or whitespace-only messages")
    
    # Duplicate messages
    message_texts = [m['message'] for m in messages]
    duplicates = [text for text, count in Counter(message_texts).items() if count > 1]
    if duplicates:
        print(f"⚠️  Found {len(duplicates)} duplicate message texts")
        duplicate_counts = Counter(message_texts)
        top_duplicates = duplicate_counts.most_common(3)
        print(f"Most duplicated messages:")
        for msg, count in top_duplicates:
            preview = msg[:50] + "..." if len(msg) > 50 else msg
            print(f"   - '{preview}' ({count} times)")
    
    # URLs in messages
    messages_with_urls = [m for m in messages if 'http' in m['message'].lower()]
    print(f"\nMessages containing URLs: {len(messages_with_urls)}")
    
    # Special characters/encoding
    special_char_messages = [m for m in messages if any(ord(c) > 127 for c in m['message'])]
    print(f"Messages with non-ASCII characters: {len(special_char_messages)}")
    
    # Semantic checks (example)
    print(f"\n🧠 SEMANTIC ANALYSIS")
    
    # Users mentioning multiple different locations
    user_locations = defaultdict(set)
    location_keywords = ['london', 'paris', 'tokyo', 'new york', 'berlin', 'sydney']
    for m in messages:
        for loc in location_keywords:
            if loc in m['message'].lower():
                user_locations[m['user_name']].add(loc)
    
    multi_location_users = {user: locs for user, locs in user_locations.items() if len(locs) > 1}
    if multi_location_users:
        print(f"Users mentioning multiple locations:")
        for user, locs in list(multi_location_users.items())[:5]:
            print(f"   - {user}: {', '.join(locs)}")
    
    # Data quality score
    print(f"\n📈 DATA QUALITY SCORE")
    issues = 0
    issues += len(short_messages)
    issues += len(empty_messages)
    issues += len(inconsistent_users) * 2  # Weight name inconsistencies higher
    issues += len(duplicates)
    
    quality_score = max(0, 100 - (issues / len(messages) * 100))
    print(f"Estimated quality score: {quality_score:.1f}/100")
    
    # Recommendations
    print(f"\n💡 RECOMMENDATIONS")
    print("1. Implement data validation at API ingestion point")
    print("2. Add unique constraints on message_id to prevent duplicates")
    print("3. Standardize user_name format (consistent casing)")
    print("4. Add timestamp validation (no future dates)")
    print("5. Filter or flag empty/very short messages")
    print("6. Consider adding message_type field (text/url/system)")
    print("7. Implement user_id to user_name consistency checks")
    
    print("\n" + "=" * 70)

async def main():
    """Main analysis function"""
    print("Fetching messages from Aurora API...")
    messages = await fetch_all_messages()
    
    if messages:
        # Save raw data
        with open('messages_data.json', 'w') as f:
            json.dump(messages, f, indent=2)
        print(f"\n✓ Saved {len(messages)} messages to messages_data.json")
        
        # Analyze
        analyze_messages(messages)
    else:
        print("No messages found!")

if __name__ == "__main__":
    asyncio.run(main())
