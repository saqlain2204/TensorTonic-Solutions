def build_context(retrieved_chunks, max_words):
    """
    Returns: labeled context containing the longest ranked prefix that fits
    """
    ans = ""
    final_words = []

    for chunk in retrieved_chunks:
        # print(chunk)
        id = chunk["id"]
        text = chunk["text"]
        text_arr = text.split()
        if len(final_words) + len(text_arr) <= max_words:
            final_words += text_arr
            ans += f"[{id}]"+"\n"+text+"\n\n"
        else:
                break

    return ans.rstrip("\n")