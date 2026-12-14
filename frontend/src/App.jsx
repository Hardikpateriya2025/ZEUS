
import { useState, useEffect, useRef } from 'react'
import {
  Send,
  Mic,
  Volume2,
  Plus,
  Activity,
  Cpu,
  ShieldCheck,
  MessageSquare,
  Settings,
  Zap,
  Bot,
  User,
  Wifi,
  Menu,
  Trash2
} from 'lucide-react'

import './App.css'

function App() {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content: "Hello! I'm ZEUS, your personal AI assistant. My systems are online and I'm ready to help. What shall we work on today?"
    }
  ])

  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [backendOnline, setBackendOnline] = useState(false)
  const [model, setModel] = useState('Checking...')
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [conversations, setConversations] = useState([])
  const [activeConversationId, setActiveConversationId] = useState('main')
  const [historyLoading, setHistoryLoading] = useState(true)
  const [recording, setRecording] = useState(false)
  const [transcribing, setTranscribing] = useState(false)
  const [speakReplies, setSpeakReplies] = useState(false)
  const mediaRecorderRef = useRef(null)
  const audioChunksRef = useRef([])

  const messagesEndRef = useRef(null)

  useEffect(() => {
    checkBackend()
    const interval = setInterval(checkBackend, 10000)
    return () => clearInterval(interval)
  }, [])

  useEffect(() => {
    async function initializeChats() {
      try {
        const response = await fetch('/api/conversations')
        if (!response.ok) throw new Error('Could not load conversations')
        const data = await response.json()
        const items = data.conversations || []
        setConversations(items)

        const initialId = items.some(item => item.id === 'main')
          ? 'main'
          : items[0]?.id

        if (initialId) {
          setActiveConversationId(initialId)
          await loadConversationHistory(initialId)
        } else {
          setMessages([])
        }
      } catch (error) {
        console.error('ZEUS conversation error:', error)
      } finally {
        setHistoryLoading(false)
      }
    }

    initializeChats()
  }, [])

  async function loadConversationHistory(conversationId) {
    const response = await fetch(
      `/api/history?conversation_id=${encodeURIComponent(conversationId)}`
    )
    if (!response.ok) throw new Error('Could not load conversation history')
    const data = await response.json()
    setMessages((data.messages || []).map(message => ({
      role: message.role,
      content: message.content
    })))
  }

  async function refreshConversations() {
    const response = await fetch('/api/conversations')
    if (!response.ok) throw new Error('Could not refresh conversations')
    const data = await response.json()
    setConversations(data.conversations || [])
  }

  async function createConversation() {
    // Reuse the current empty chat instead of creating duplicate blank chats.
    // A new conversation is created only after the current chat has content.
    if (loading || historyLoading || messages.length === 0) return
    try {
      const response = await fetch('/api/conversations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: 'New chat' })
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not create chat')

      await refreshConversations()
      setActiveConversationId(data.conversation.id)
      setMessages([])
      setInput('')
    } catch (error) {
      console.error('ZEUS new chat error:', error)
      alert(error.message)
    }
  }

  async function switchConversation(conversationId) {
    if (loading || conversationId === activeConversationId) return
    setHistoryLoading(true)
    try {
      await loadConversationHistory(conversationId)
      setActiveConversationId(conversationId)
      setInput('')
    } catch (error) {
      console.error('ZEUS switch chat error:', error)
      alert(error.message)
    } finally {
      setHistoryLoading(false)
    }
  }

  async function deleteConversation(event, conversationId) {
    event.stopPropagation()
    if (conversationId === 'main') {
      alert('The original conversation cannot be deleted. You can clear its messages.')
      return
    }
    if (loading) return
    if (!window.confirm('Delete this conversation and its messages?')) return

    try {
      const response = await fetch(
        `/api/conversations/${encodeURIComponent(conversationId)}`,
        { method: 'DELETE' }
      )
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not delete chat')

      const remaining = conversations.filter(item => item.id !== conversationId)
      await refreshConversations()
      if (activeConversationId === conversationId) {
        const nextId = remaining.some(item => item.id === 'main')
          ? 'main'
          : remaining[0]?.id
        if (nextId) {
          setActiveConversationId(nextId)
          await loadConversationHistory(nextId)
        } else {
          setMessages([])
          setActiveConversationId('main')
        }
      }
    } catch (error) {
      console.error('ZEUS delete chat error:', error)
      alert(error.message)
    }
  }

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: 'smooth'
    })
  }, [messages, loading])

  async function checkBackend() {
    try {
      const response = await fetch('/api/status')

      if (!response.ok) {
        throw new Error('Backend unavailable')
      }

      const data = await response.json()

      setBackendOnline(
        data.ollama === 'connected' && data.model_available
      )

      setModel(data.model || 'Unknown model')
    } catch {
      setBackendOnline(false)
      setModel('Disconnected')
    }
  }

  async function sendMessage(event) {
    event?.preventDefault()

    const text = input.trim()

    if (!text || loading) return

    setMessages(previous => [
      ...previous,
      {
        role: 'user',
        content: text
      }
    ])

    setInput('')
    setLoading(true)

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          message: text,
          conversation_id: activeConversationId
        })
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Something went wrong')
      }

      setMessages(previous => [
        ...previous,
        {
          role: 'assistant',
          content: data.assistant
        }
      ])
      if (speakReplies) speakText(data.assistant)
      await refreshConversations()

    } catch (error) {
      setMessages(previous => [
        ...previous,
        {
          role: 'assistant',
          content: `Connection error: ${error.message}`
        }
      ])
    } finally {
      setLoading(false)
    }
  }


  async function toggleRecording() {
    if (recording) {
      mediaRecorderRef.current?.stop()
      setRecording(false)
      return
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      alert('Voice recording is not supported in this browser. Try Chrome or Safari on your Mac.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' : ''
      const recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined)
      mediaRecorderRef.current = recorder
      audioChunksRef.current = []
      recorder.ondataavailable = event => {
        if (event.data.size) audioChunksRef.current.push(event.data)
      }
      recorder.onstop = async () => {
        stream.getTracks().forEach(track => track.stop())
        const blob = new Blob(audioChunksRef.current, { type: recorder.mimeType || 'audio/webm' })
        if (!blob.size) { alert('No audio was recorded. Please try again.'); return }
        const ext = blob.type.includes('mp4') ? 'm4a' : blob.type.includes('ogg') ? 'ogg' : blob.type.includes('wav') ? 'wav' : 'webm'
        const form = new FormData()
        form.append('file', blob, `zeus-recording.${ext}`)
        setTranscribing(true)
        try {
          const response = await fetch('/api/voice/transcribe', { method: 'POST', body: form })
          const data = await response.json()
          if (!response.ok) throw new Error(data.detail || 'Transcription failed')
          setInput(data.text || '')
        } catch (error) {
          alert(`ZEUS voice error: ${error.message}`)
        } finally { setTranscribing(false) }
      }
      recorder.start()
      setRecording(true)
    } catch (error) {
      alert(`Could not access your microphone: ${error.message}`)
    }
  }

  function speakText(text) {
    if (!('speechSynthesis' in window)) { alert('Speech output is not supported in this browser.'); return }
    window.speechSynthesis.cancel()
    const utterance = new SpeechSynthesisUtterance(text)
    utterance.rate = 1
    window.speechSynthesis.speak(utterance)
  }

  async function clearChat() {
    try {
      const response = await fetch(
        `/api/history?conversation_id=${encodeURIComponent(activeConversationId)}`,
        { method: 'DELETE' }
      )

      if (!response.ok) {
        throw new Error('Could not clear saved memory')
      }

      setMessages([])
      await refreshConversations()
    } catch (error) {
      console.error('ZEUS memory error:', error)
      alert('Could not clear saved conversation history.')
    }
  }

  return (
    <div className="zeus-app">

      <aside className={`sidebar ${sidebarOpen ? '' : 'collapsed'}`}>

        <div className="brand">
          <div className="brand-icon">
            <Zap size={23} />
          </div>

          {sidebarOpen && (
            <div>
              <h2>ZEUS</h2>
              <span>PERSONAL AI SYSTEM</span>
            </div>
          )}
        </div>

        <button
          className="new-chat"
          onClick={createConversation}
        >
          <Plus size={18} />
          {sidebarOpen && 'New conversation'}
        </button>

        <div className="sidebar-section">
          {sidebarOpen && <span className="section-label">WORKSPACE</span>}

          <button className="nav-item active">
            <MessageSquare size={18} />
            {sidebarOpen && 'AI Assistant'}
          </button>

          <button className="nav-item">
            <Activity size={18} />
            {sidebarOpen && 'System Monitor'}
          </button>

          <button className="nav-item">
            <Cpu size={18} />
            {sidebarOpen && 'AI Models'}
          </button>

          <button className="nav-item">
            <ShieldCheck size={18} />
            {sidebarOpen && 'Security'}
          </button>
        </div>

        <div className="sidebar-section conversation-section">
          {sidebarOpen && <span className="section-label">YOUR CHATS</span>}
          {sidebarOpen && (
            <div className="conversation-list">
              {conversations.map(conversation => (
                <div
                  className={`conversation-item ${activeConversationId === conversation.id ? 'active' : ''}`}
                  key={conversation.id}
                >
                  <button
                    className="conversation-select"
                    onClick={() => switchConversation(conversation.id)}
                    disabled={loading || historyLoading}
                    title={conversation.title}
                  >
                    <MessageSquare size={16} />
                    <span>{conversation.title}</span>
                  </button>
                  {conversation.id !== 'main' && (
                    <button
                      className="conversation-delete"
                      onClick={event => deleteConversation(event, conversation.id)}
                      title="Delete conversation"
                      aria-label={`Delete ${conversation.title}`}
                      disabled={loading}
                    >
                      <Trash2 size={14} />
                    </button>
                  )}
                </div>
              ))}
              {!conversations.length && (
                <span className="conversation-empty">No saved chats yet</span>
              )}
            </div>
          )}
        </div>

        <div className="sidebar-bottom">
          <div className="profile">
            <div className="avatar">Z</div>

            {sidebarOpen && (
              <div className="profile-info">
                <strong>ZEUS CORE</strong>
                <span>Local environment</span>
              </div>
            )}

            <Settings size={17} />
          </div>
        </div>

      </aside>

      <main className="main-area">

        <header className="topbar">

          <button
            className="icon-button"
            onClick={() => setSidebarOpen(!sidebarOpen)}
          >
            <Menu size={20} />
          </button>

          <div className="topbar-title">
            <span>COMMAND CENTER</span>
            <h3>{conversations.find(item => item.id === activeConversationId)?.title || 'AI Assistant'}</h3>
          </div>

          <div className="system-status">
            <span className={`status-dot ${backendOnline ? 'online' : ''}`} />

            <span>
              {backendOnline ? 'SYSTEM ONLINE' : 'CONNECTING'}
            </span>
          </div>

        </header>

        <section className="dashboard">

          <div className="welcome">

            <div className="eyebrow">
              <span className="pulse-dot" />
              ZEUS INTELLIGENCE SYSTEM
            </div>

            <h1>
              Intelligence at
              <span> your command.</span>
            </h1>

            <p>
              Your personal AI workspace. Ask questions, explore ideas,
              and get things done.
            </p>

          </div>

          <div className="metrics">

            <div className="metric-card">
              <div className="metric-icon">
                <Wifi size={19} />
              </div>

              <div>
                <span>BACKEND</span>
                <strong>{backendOnline ? 'Connected' : 'Offline'}</strong>
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-icon">
                <Bot size={19} />
              </div>

              <div>
                <span>AI MODEL</span>
                <strong>{model}</strong>
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-icon">
                <ShieldCheck size={19} />
              </div>

              <div>
                <span>ENVIRONMENT</span>
                <strong>Local & Private</strong>
              </div>
            </div>

          </div>

          <div className="chat-panel">

            <div className="chat-header">
              <div>
                <span className="chat-live-dot" />
                <strong>ZEUS CONVERSATION</strong>
              </div>

              <button
                className="icon-button clear-button"
                onClick={clearChat}
                title="Clear conversation"
              >
                <Trash2 size={17} />
              </button>
            </div>

            <div className="messages">

              {historyLoading && (
                <div className="message assistant">
                  <div className="message-content">
                    <span className="message-author">ZEUS</span>
                    <p>Loading conversation...</p>
                  </div>
                </div>
              )}

              {!historyLoading && messages.map((message, index) => (

                <div
                  className={`message ${message.role}`}
                  key={index}
                >

                  <div className="message-avatar">
                    {message.role === 'assistant'
                      ? <Zap size={17} />
                      : <User size={17} />
                    }
                  </div>

                  <div className="message-content">
                    <span className="message-author">
                      {message.role === 'assistant' ? 'ZEUS' : 'YOU'}
                    </span>

                    <p>{message.content}</p>
                  </div>

                </div>

              ))}

              {loading && (
                <div className="message assistant">

                  <div className="message-avatar">
                    <Zap size={17} />
                  </div>

                  <div className="message-content">
                    <span className="message-author">ZEUS</span>

                    <div className="typing">
                      <span />
                      <span />
                      <span />
                    </div>
                  </div>

                </div>
              )}

              <div ref={messagesEndRef} />

            </div>

            <form className="chat-input" onSubmit={sendMessage}>

              <input
                type="text"
                placeholder="Message ZEUS..."
                value={input}
                onChange={event => setInput(event.target.value)}
                disabled={loading}
              />

              <button
                type="button"
                className="mic-button"
                title={recording ? 'Stop recording' : transcribing ? 'Transcribing locally...' : 'Start voice recording'}
                onClick={toggleRecording}
                disabled={loading || transcribing}
                style={{ color: recording ? '#ef4444' : undefined, opacity: transcribing ? 0.6 : 1 }}
              >
                <Mic size={19} />
              </button>
              <button
                type="button"
                className="mic-button"
                title={speakReplies ? 'Turn spoken replies off' : 'Turn spoken replies on'}
                onClick={() => setSpeakReplies(value => !value)}
                aria-label="Toggle spoken replies"
                style={{ color: speakReplies ? '#22c55e' : undefined }}
              >
                <Volume2 size={19} />
              </button>

              <button
                type="submit"
                className="send-button"
                disabled={!input.trim() || loading}
              >
                <Send size={18} />
              </button>

            </form>

            <div className="chat-footer">
              <span>POWERED BY LOCAL AI</span>
              <span>GEMMA 3 · OLLAMA</span>
            </div>

          </div>

          <footer className="dashboard-footer">
            <span>ZEUS PERSONAL AI SYSTEM</span>
            <span>VERSION 1.0.0 · LOCAL MODE</span>
          </footer>

        </section>

      </main>

    </div>
  )
}

export default App
