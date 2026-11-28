"""Send a big video (up to 2 GB) to the editor's chat as the studio bot, over Telegram's app protocol (the bot service stops at 50 MB).

  python studio/longform/tg_upload.py <file.mp4> "<caption>" [--to <chat id>]

Needs TG_API_ID and TG_API_HASH (an app id + hash from my.telegram.org; an existing pair works too: they belong to the account,
not to a bot), plus TG_BOT_TOKEN and TG_CHAT_ID. The chat must have written to the bot once. With --to, a channel id (-100...) works
when the bot is an admin of the channel. Prints nothing private.
"""
import asyncio
import os
import subprocess
import sys


async def send(path, caption, to=None):
    from telethon import TelegramClient
    from telethon.sessions import StringSession
    from telethon.tl.functions.channels import GetChannelsRequest
    from telethon.tl.types import DocumentAttributeVideo, InputChannel, InputPeerUser
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "csv=p=0:s=,", path],
                          capture_output=True, text=True).stdout.split()
    w, h = (int(x) for x in info[0].split(",")[:2])
    secs = int(float(info[1].split(",")[-1])) if len(info) > 1 else 0
    thumb = path + ".jpg"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "60", "-i", path, "-frames:v", "1", "-vf", "scale=320:-2", thumb])
    clean = lambda v: v.replace(chr(0xFEFF), "").strip()               # a saved key may carry an invisible marker or a newline
    client = TelegramClient(StringSession(), int(clean(os.environ["TG_API_ID"])), clean(os.environ["TG_API_HASH"]), receive_updates=False)
    await client.start(bot_token=os.environ["TG_BOT_TOKEN"])
    try:
        to = int(to or os.environ["TG_CHAT_ID"])
        if str(to).startswith("-100"):                       # a channel: the bot looks it up with access hash 0
            peer = (await client(GetChannelsRequest([InputChannel(int(str(to)[4:]), 0)]))).chats[0]
        else:
            peer = InputPeerUser(to, 0)
        sent = await client.send_file(peer, path, caption=caption[:1000], supports_streaming=True,
                               thumb=thumb if os.path.exists(thumb) else None,
                               attributes=[DocumentAttributeVideo(duration=secs, w=w, h=h, supports_streaming=True)])
        print("message_id", sent.id)
    finally:
        await client.disconnect()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--to"]
    to = sys.argv[sys.argv.index("--to") + 1] if "--to" in sys.argv else None
    if to:
        args.remove(to)
    asyncio.run(send(args[0], args[1] if len(args) > 1 else "", to))
