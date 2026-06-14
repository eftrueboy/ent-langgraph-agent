import { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import { 
  Send, 
  Upload, 
  FileText, 
  Bot, 
  User, 
  Loader2, 
  AlertCircle,
  CheckCircle,
  XCircle,
  BookOpen,
  MessageSquare,
  Settings
} from 'lucide-react'

const API_BASE = '/api'

/** 正文已含「答案来源」时不再展示底部「参考来源」，避免与 Executor 内联引用重复 */
function getVisibleReferenceSources(msg) {
  if (!msg.sources?.length) return []
  if (msg.content && msg.content.includes('答案来源')) return []
  return [...new Set(msg.sources)]
}

function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadStatus, setUploadStatus] = useState(null)
  const [sessionId, setSessionId] = useState(() => crypto.randomUUID())
  const messagesEndRef = useRef(null)
  const fileInputRef = useRef(null)

  const startNewChat = () => {
    setSessionId(crypto.randomUUID())
    setMessages([])
    setUploadStatus(null)
  }

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const handleSend = async (e) => {
    e.preventDefault()
    if (!input.trim() || isLoading) return

    const userMessage = { role: 'user', content: input.trim() }
    setMessages(prev => [...prev, userMessage])
    setInput('')
    setIsLoading(true)

    try {
      const response = await fetch(`${API_BASE}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: userMessage.content,
          session_id: sessionId
        })
      })

      if (!response.ok) throw new Error('请求失败')

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let assistantMessage = { role: 'assistant', content: '', sources: [], isStreaming: true }
      setMessages(prev => [...prev, assistantMessage])

      let buffer = ''
      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''

        for (const line of lines) {
          if (!line.trim()) continue
          if (!line.startsWith('data: ')) continue

          const dataStr = line.slice(6).trim()
          if (!dataStr) continue

          try {
            const data = JSON.parse(dataStr)
            if (data.type === 'metadata') {
              setMessages(prev => prev.map((msg, idx) => 
                idx === prev.length - 1 
                  ? { ...msg, thought: data.thought, sources: data.sources } 
                  : msg
              ))
            } else if (data.type === 'content') {
              setMessages(prev => prev.map((msg, idx) =>
                idx === prev.length - 1
                  ? { ...msg, content: msg.content + data.delta, thought: null }
                  : msg
              ))
            } else if (data.type === 'end') {
              setMessages(prev => prev.map((msg, idx) =>
                idx === prev.length - 1
                  ? { ...msg, isStreaming: false }
                  : msg
              ))
            } else if (data.type === 'error') {
              setMessages(prev => prev.map((msg, idx) =>
                idx === prev.length - 1
                  ? { ...msg, content: `❌ 错误: ${data.message}`, isStreaming: false }
                  : msg
              ))
            }
          } catch (e) {
            console.error('解析失败:', e, dataStr)
          }
        }
      }
    } catch (error) {
      console.error('发送失败:', error)
      setMessages(prev => [...prev, { 
        role: 'assistant', 
        content: '❌ 抱歉，发生了错误，请重试。',
        isStreaming: false 
      }])
    } finally {
      setIsLoading(false)
    }
  }

  const handleFileUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return

    setUploading(true)
    setUploadStatus({ type: 'uploading', message: '正在上传...' })

    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData
      })

      const result = await response.json()
      
      if (result.error) {
        setUploadStatus({ type: 'error', message: result.error })
      } else {
        setUploadStatus({ 
          type: 'success', 
          message: `${file.name} 入库成功！(共 ${result.chunks_count} 个片段)` 
        })
      }
    } catch (error) {
      setUploadStatus({ type: 'error', message: '上传失败，请重试' })
    } finally {
      setUploading(false)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 flex">
      {/* Sidebar */}
      <div className="w-72 bg-white border-r border-gray-200 flex flex-col">
        <div className="p-6 border-b border-gray-200">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-blue-600 rounded-lg flex items-center justify-center">
              <Bot className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="font-bold text-gray-900">Enterprise-RAG-Agent</h1>
              <p className="text-xs text-gray-500">基于 RAG 的智能办公助手</p>
            </div>
          </div>
        </div>

        <div className="flex-1 overflow-auto p-4">
          <div className="space-y-2">
            <button 
              onClick={startNewChat}
              className="w-full flex items-center gap-3 px-4 py-3 rounded-lg hover:bg-gray-100 text-left"
            >
              <MessageSquare className="w-5 h-5 text-gray-500" />
              <span className="text-sm text-gray-700">新对话</span>
            </button>
            <button className="w-full flex items-center gap-3 px-4 py-3 rounded-lg hover:bg-gray-100 text-left">
              <Settings className="w-5 h-5 text-gray-500" />
              <span className="text-sm text-gray-700">设置</span>
            </button>
          </div>
        </div>

        {/* Upload Section */}
        <div className="p-4 border-t border-gray-200">
          <div className="space-y-3">
            <label className="flex items-center justify-center gap-2 px-4 py-3 bg-blue-50 text-blue-700 rounded-lg cursor-pointer hover:bg-blue-100 transition-colors">
              <Upload className="w-5 h-5" />
              <span className="font-medium">上传文档</span>
              <input 
                type="file" 
                ref={fileInputRef}
                className="hidden" 
                accept=".pdf,.docx,.doc,.txt,.md"
                onChange={handleFileUpload}
                disabled={uploading}
              />
            </label>
            
            {uploadStatus && (
              <div className={`p-3 rounded-lg text-sm flex items-center gap-2 ${
                uploadStatus.type === 'uploading' ? 'bg-blue-50 text-blue-700' :
                uploadStatus.type === 'success' ? 'bg-green-50 text-green-700' :
                'bg-red-50 text-red-700'
              }`}>
                {uploadStatus.type === 'uploading' && <Loader2 className="w-4 h-4 animate-spin" />}
                {uploadStatus.type === 'success' && <CheckCircle className="w-4 h-4" />}
                {uploadStatus.type === 'error' && <XCircle className="w-4 h-4" />}
                {uploadStatus.message}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 flex flex-col">
        {/* Header */}
        <div className="bg-white border-b border-gray-200 px-8 py-4">
          <div className="max-w-4xl mx-auto">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <BookOpen className="w-6 h-6 text-gray-600" />
                <h2 className="text-lg font-semibold text-gray-900">Enterprise-RAG-Agent</h2>
              </div>
            </div>
          </div>
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-auto p-8">
          <div className="max-w-4xl mx-auto space-y-6">
            {messages.length === 0 ? (
              <div className="text-center py-20">
                <div className="w-20 h-20 bg-gray-100 rounded-full flex items-center justify-center mx-auto mb-6">
                  <Bot className="w-10 h-10 text-gray-400" />
                </div>
                <h3 className="text-xl font-semibold text-gray-900 mb-2">欢迎使用 Enterprise-RAG-Agent</h3>
                <p className="text-gray-500 max-w-md mx-auto">
                  基于 RAG + Agent 的智能办公助手，支持多轮对话、工具调用与知识库问答。
                </p>
              </div>
            ) : (
              messages.map((msg, idx) => (
                <div 
                  key={idx} 
                  className={`flex gap-4 ${msg.role === 'user' ? 'flex-row-reverse' : ''}`}
                >
                  <div className={`flex-shrink-0 w-10 h-10 rounded-full flex items-center justify-center ${
                    msg.role === 'user' 
                      ? 'bg-blue-600' 
                      : 'bg-gray-200'
                  }`}>
                    {msg.role === 'user' ? (
                      <User className="w-5 h-5 text-white" />
                    ) : (
                      <Bot className="w-5 h-5 text-gray-600" />
                    )}
                  </div>
                  <div className={`flex-1 max-w-[80%] ${msg.role === 'user' ? 'text-right' : ''}`}>
                    <div className={`inline-block px-4 py-3 rounded-2xl ${
                      msg.role === 'user'
                        ? 'bg-blue-600 text-white'
                        : 'bg-white border border-gray-200 text-gray-900'
                    }`}>
                      <div className="markdown-content" style={{ lineHeight: '1.6' }}>
                        <ReactMarkdown>{msg.content}</ReactMarkdown>
                        {msg.isStreaming && (
                          <span className="inline-block w-2 h-4 bg-current ml-1 animate-pulse align-middle" />
                        )}
                      </div>
                      
                      {msg.thought && (
                        <div className={`mt-3 p-3 rounded-lg text-sm ${
                          msg.role === 'user' 
                            ? 'bg-blue-700 text-blue-100' 
                            : 'bg-gray-50 text-gray-600'
                        }`}>
                          <div className="flex items-center gap-2 mb-1">
                            <AlertCircle className="w-4 h-4" />
                            <span className="font-medium">思考过程</span>
                          </div>
                          {msg.thought}
                        </div>
                      )}
                      
                      {(() => {
                        const refSources = getVisibleReferenceSources(msg)
                        return refSources.length > 0 ? (
                        <div className={`mt-3 p-3 rounded-lg text-sm ${
                          msg.role === 'user' 
                            ? 'bg-blue-700 text-blue-100' 
                            : 'bg-gray-50 text-gray-600'
                        }`}>
                          <div className="flex items-center gap-2 mb-2">
                            <FileText className="w-4 h-4" />
                            <span className="font-medium">参考来源</span>
                          </div>
                          <div className="flex flex-wrap gap-2">
                            {refSources.map((source, i) => (
                              <span 
                                key={i}
                                className="px-2 py-1 bg-white/20 rounded text-xs"
                              >
                                {source}
                              </span>
                            ))}
                          </div>
                        </div>
                        ) : null
                      })()}
                    </div>
                  </div>
                </div>
              ))
            )}
            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* Input */}
        <div className="bg-white border-t border-gray-200 p-6">
          <div className="max-w-4xl mx-auto">
            <form onSubmit={handleSend} className="flex gap-4">
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="输入您的问题..."
                disabled={isLoading}
                className="flex-1 px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={!input.trim() || isLoading}
                className="px-6 py-3 bg-blue-600 text-white rounded-xl hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors flex items-center gap-2"
              >
                {isLoading ? (
                  <Loader2 className="w-5 h-5 animate-spin" />
                ) : (
                  <Send className="w-5 h-5" />
                )}
                发送
              </button>
            </form>
            <p className="text-center text-xs text-gray-500 mt-3">
              支持 PDF、Word、TXT、Markdown 格式
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}

export default App
