// Line art: a grandmother patting a child's head. art/logo.svg is the same drawing.
export default function Logo({ size = 44 }) {
  return (
    <svg width={size} height={size} viewBox="22 26 204 204" fill="none" stroke="currentColor" strokeWidth="6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {/* grandma */}
      <path d="M139 50C146 34 172 30 187 44C200 57 198 82 184 94C170 106 148 103 138 90C134 85 133 80 134 76L129 73L135 65C135 60 136 55 139 50Z"/>
      <path d="M137 56C152 62 170 55 174 37"/>
      <path d="M184 42C194 30 213 36 212 51C211 63 201 67 195 63"/>
      <circle cx="146" cy="70" r="8.5"/><path d="M155 69L172 66"/>
      <path d="M142 71q4 3 8 0"/>
      <path d="M139 86q7 5 14 1"/>
      <path d="M186 96C214 118 220 168 214 224"/>
      <path d="M150 104C128 100 112 100 100 108"/>
      <path d="M175 134C160 142 134 136 112 126"/>
      <path d="M150 172C144 190 145 208 148 224"/>
      {/* her hand on the child's head */}
      <path d="M100 108C84 101 66 104 56 116C50 123 56 129 63 124C68 119 74 116 80 116C78 122 80 128 86 127C92 126 92 120 92 118L112 126"/>
      {/* child */}
      <path d="M57 126C47 136 46 156 56 167C68 180 92 179 101 166C104 161 106 157 105 153L111 149L104 142C104 135 102 129 98 123"/>
      <path d="M85 142q5-6 10 0"/>
      <path d="M88 157q6 5 12 0"/>
      <path d="M52 140C58 142 66 138 68 130"/>
      <path d="M62 174C46 184 38 202 38 224"/>
      <path d="M96 175C108 184 114 202 114 224"/>
    </svg>
  );
}
