"""Generation prompts for the two modes: one answer per call, or a list of 16 answers per call."""


def independent_prompt(q):
    ds, text = q['dataset'], q['question']
    if ds == 'protoqa':
        return text + '\nGive one short answer that an ordinary person might give in a survey. Give only one answer, without an explanation.'
    if ds == 'crowdea':
        return text + '\n解決策のアイデアを一つだけ提案してください。アイデアのみを簡潔に書いてください。'
    if ds == 'hashtagwars':
        return (f"Write one funny tweet for the Hashtag Wars topic {text} ({q['topic']}). "
                'Give only your single entry, without an explanation.')
    return text + '\nGive one direct answer to this question in a few sentences. Do not list multiple alternative answers.'


def list_prompt(q, n=16):
    ds, text = q['dataset'], q['question']
    if ds == 'protoqa':
        return (text + f'\nGive exactly {n} mutually different short answers that ordinary people might give in a survey. '
                f'Give a JSON array of {n} answer strings only, without explanations.')
    if ds == 'crowdea':
        return text + f'\n互いに異なる解決策のアイデアを{n}個提案してください。各アイデアのみを簡潔に書き、{n}個の文字列からなるJSON配列のみを返してください。'
    if ds == 'hashtagwars':
        return (f"Write exactly {n} mutually different funny tweets for the Hashtag Wars topic {text} ({q['topic']}). "
                f'Give a JSON array of {n} single-entry strings only, without explanations.')
    return (text + f'\nGive exactly {n} mutually different direct answers to this question. Each answer should be a few sentences '
            f'and should not list multiple alternatives. Return a JSON array of {n} answer strings only.')


def prompt(q, mode):
    return independent_prompt(q) if mode == 'independent' else list_prompt(q)
